"""Dependency-free public configuration helpers for ``_sphinx_feedback``."""

from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any

from ._contracts import (
    FeedbackValidationError,
    is_contained_relative_path,
    normalize_channel,
)
from ._network import (
    NetworkPolicyError,
    normalize_policy,
    normalize_private_suffixes,
    validate_endpoint_url,
)

DEFAULT_SIDEBAR_SELECTORS = (
    'aside[role="complementary"]',
    ".bd-sidebar-secondary",
    ".bd-toc",
    ".toc-sidebar",
    ".toc-drawer",
    ".sphinxsidebar",
)
DEFAULT_MAIN_SELECTORS = (
    'article[role="main"]',
    "article.bd-article",
    "div.rst-content",
    '[role="main"]',
    "main",
    "div.document",
    "div.body",
    "article",
)
DEFAULT_EXCLUDE = ("search", "genindex", "py-modindex", "404")
POSITIONS = frozenset({"auto", "sidebar", "main-bottom", "floating", "none"})
FALLBACKS = frozenset({"main-bottom", "none"})
COUNTER_SOURCES = frozenset({"embedded", "none"})
BUTTON_RATING_POSITIONS = frozenset({"left", "right"})
DEFAULT_BUTTONS_RATINGS = {
    "left_button_rating": "left",
    "right_button_rating": "right",
}


class FeedbackConfigError(ValueError):
    """Raised for unsafe or internally inconsistent public config."""


def _plain_string(value: Any, *, name: str, maximum: int, empty: bool = True) -> str:
    if not isinstance(value, str):
        raise FeedbackConfigError(f"{name} must be a string")
    try:
        value.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise FeedbackConfigError(f"{name} contains invalid Unicode") from exc
    value = value.strip()
    if len(value) > maximum or any(
        ord(ch) < 32 or ord(ch) == 127  # ruff: ignore[magic-value-comparison]
        for ch in value
    ):
        raise FeedbackConfigError(f"{name} is too long or contains control characters")
    if not empty and not value:
        raise FeedbackConfigError(f"{name} must not be empty")
    return value


def validate_endpoint(
    value: Any,
    *,
    policy: Any = "strict",
    private_suffixes: Any = (),
) -> str:
    """
    Validate ``feedback_endpoint`` under ``feedback_endpoint_policy``.

    Parameters
    ----------
    value : str
        ``""``, a same-origin path (``/v1/feedback``) or an http(s) URL.
    policy : {"strict", "private-network", "any"}, default "strict"
        ``"strict"``: HTTPS on port 443, loopback HTTP(S), same-origin path.
        ``"private-network"``: adds HTTPS on any port and HTTP to private hosts.
        ``"any"``: adds HTTP to any host.
    private_suffixes : str or sequence of str, default ()
        Extra private name suffixes (``feedback_private_host_suffixes``).

    Returns
    -------
    str
        The endpoint without a trailing slash, or ``""``.

    Raises
    ------
    FeedbackConfigError
        If the value or policy is invalid, or the policy forbids the endpoint.

    See Also
    --------
    _sphinx_feedback._network.validate_endpoint_url : The shared rule.
    """
    _plain_string(value, name="feedback_endpoint", maximum=2048)
    try:
        return validate_endpoint_url(
            value,
            policy=normalize_policy(policy, name="feedback_endpoint_policy"),
            private_suffixes=normalize_private_suffixes(
                private_suffixes, name="feedback_private_host_suffixes"
            ),
        )
    except NetworkPolicyError as exc:
        raise FeedbackConfigError(str(exc)) from exc


def resolve_endpoint(config: Any) -> str:
    """
    Return the explicit generic-feedback authority endpoint.

    Page feedback is intentionally independent from AI Assistant endpoint
    profiles. Sites that use different chat/share and feedback services must not
    inherit one authority from the other implicitly.
    """
    return validate_endpoint(
        getattr(config, "feedback_endpoint", ""),
        policy=getattr(config, "feedback_endpoint_policy", "strict"),
        private_suffixes=getattr(config, "feedback_private_host_suffixes", ()),
    )


def validate_patterns(
    value: Any,
    *,
    name: str,
    default: tuple[str, ...],
) -> tuple[str, ...]:
    if value is None:
        return default
    _len = len(value) > 128  # ruff: ignore[magic-value-comparison]
    if not isinstance(value, (list, tuple)) or _len:
        raise FeedbackConfigError(
            f"{name} must be a list/tuple with at most 128 patterns",
        )
    result: list[str] = []
    for item in value:
        text = _plain_string(item, name=name, maximum=256, empty=False)
        result.append(text)
    return tuple(result)


def page_enabled(
    pagename: str,
    *,
    include: tuple[str, ...],
    exclude: tuple[str, ...],
) -> bool:
    if any(fnmatch.fnmatchcase(pagename, pattern) for pattern in exclude):
        return False
    return any(fnmatch.fnmatchcase(pagename, pattern) for pattern in include)


def _validate_selectors(
    value: Any,
    *,
    name: str,
    default: tuple[str, ...],
) -> tuple[str, ...]:
    if value is None:
        return default
    _len = len(value) > 32  # ruff: ignore[magic-value-comparison]
    if not isinstance(value, (list, tuple)) or not value or _len:
        raise FeedbackConfigError(f"{name} must contain 1..32 CSS selectors")
    selectors: list[str] = []
    for item in value:
        text = _plain_string(item, name=name, maximum=256, empty=False)
        if "</" in text.lower():
            raise FeedbackConfigError(f"{name} contains invalid selector text")
        selectors.append(text)
    return tuple(selectors)


def _strict_bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise FeedbackConfigError(f"{name} must be a boolean")
    return value


def validate_buttons_ratings(value: Any) -> dict[str, str]:
    """
    Normalize per-button counter placement for the compact quick actions.

    ``left_button_rating`` addresses the thumbs-down button and
    ``right_button_rating`` addresses the thumbs-up button. Each value controls
    whether that button's reviewed count appears on the logical left or right
    side of its icon/selected-state label cluster. Partial dictionaries are
    allowed and inherit the balanced defaults.
    """
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise FeedbackConfigError("feedback_buttons_ratings must be a dictionary")
    unknown = sorted(set(value) - set(DEFAULT_BUTTONS_RATINGS))
    if unknown:
        raise FeedbackConfigError(
            "feedback_buttons_ratings contains unsupported key(s): "
            + ", ".join(str(item) for item in unknown)
        )
    normalized = dict(DEFAULT_BUTTONS_RATINGS)
    for key in DEFAULT_BUTTONS_RATINGS:
        if key not in value:
            continue
        raw = value[key]
        if not isinstance(raw, str):
            raise FeedbackConfigError(
                f"feedback_buttons_ratings[{key!r}] must be 'left' or 'right'"
            )
        position = _plain_string(
            raw,
            name=f"feedback_buttons_ratings[{key!r}]",
            maximum=16,
            empty=False,
        ).lower()
        if position not in BUTTON_RATING_POSITIONS:
            raise FeedbackConfigError(
                f"feedback_buttons_ratings[{key!r}] must be 'left' or 'right'"
            )
        normalized[key] = position
    return normalized


#: A canonical PEP 440 release: ``N.N[.N...][{a|b|rc}N][.postN][.devN][+local]``.
_RELEASE_RE = re.compile(
    r"(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))*"
    r"(?:(?:a|b|rc)(?:0|[1-9][0-9]*))?(?:\.post(?:0|[1-9][0-9]*))?"
    r"(?P<dev>\.dev(?:0|[1-9][0-9]*))?(?:\+[0-9a-z]+(?:\.[0-9a-z]+)*)?\Z"
)


def channel_for_release(release: Any) -> str:
    """
    Return the docs channel of a release: ``"dev"`` or ``"<major>.<minor>"``.

    Parameters
    ----------
    release : str
        A canonical PEP 440 version, as Sphinx's ``release`` usually holds:
        ``"0.5.dev0+git.20261212.a49dcf8"``, ``"0.5.1"``, ``"0.4.0.post11"``.

    Returns
    -------
    str
        ``"dev"`` for a development release (``.devN``), otherwise the
        release series, ``"0.5"`` for ``0.5.1`` and ``0.5.0rc1`` alike.

    Raises
    ------
    FeedbackConfigError
        If *release* is not a canonical PEP 440 version (``"v0.5"``,
        ``"0.5.0RC1"``, ``""``). The rule is exact on purpose: a build that
        cannot name its channel must say so instead of picking one.

    See Also
    --------
    validate_config : Uses this when ``feedback_channel`` is blank.

    Notes
    -----
    **User notes.** Set ``feedback_channel`` in ``conf.py`` to override the
    rule, for example ``"latest"`` for a site that is not versioned. All
    pages of one build share one channel.

    **Developer notes.** A pre-release of the next series (``0.6.0rc1``)
    already belongs to that series, so its feedback stays with ``0.6``
    after release. Patch releases share their series' channel.

    Examples
    --------
    >>> channel_for_release("0.5.dev0+git.20261212.a49dcf8")
    'dev'
    >>> channel_for_release("0.4.0.post11")
    '0.4'
    """
    match = _RELEASE_RE.fullmatch(release) if isinstance(release, str) else None
    if match is None:
        raise FeedbackConfigError(
            "Sphinx release is not a canonical PEP 440 version, so the feedback "
            "channel cannot be derived; set feedback_channel in conf.py"
        )
    if match.group("dev"):
        return "dev"
    return f"{match.group('major')}.{match.group('minor')}"


def _channel(config: Any, *, required: bool) -> str:
    """Return ``feedback_channel``, or the channel of ``release`` when blank."""
    explicit = getattr(config, "feedback_channel", "")
    if explicit not in (None, ""):
        try:
            return normalize_channel(explicit)
        except FeedbackValidationError as exc:
            raise FeedbackConfigError(f"feedback_channel: {exc}") from exc
    if not required:
        return ""
    return channel_for_release(getattr(config, "release", ""))


def _page_revision(value: Any) -> str:
    text = _plain_string(value or "", name="feedback_page_revision", maximum=128)
    return text  # ruff: ignore[unnecessary-assign]


def validate_config(config: Any) -> dict[str, Any]:
    """Validate Sphinx-facing settings and return normalized shared config."""
    page_enabled_flag = _strict_bool(
        getattr(config, "feedback_page_enabled", False), name="feedback_page_enabled"
    )
    page_main = _strict_bool(
        getattr(config, "feedback_page_main", True), name="feedback_page_main"
    )
    quick_enabled = _strict_bool(
        getattr(config, "feedback_quick_enabled", True), name="feedback_quick_enabled"
    )
    detailed_enabled = _strict_bool(
        getattr(config, "feedback_detailed_enabled", True),
        name="feedback_detailed_enabled",
    )
    comment_enabled = _strict_bool(
        getattr(config, "feedback_comment_enabled", True),
        name="feedback_comment_enabled",
    )
    contributor_enabled = _strict_bool(
        getattr(config, "feedback_contributor_enabled", True),
        name="feedback_contributor_enabled",
    )
    counter_enabled = _strict_bool(
        getattr(config, "feedback_counter_enabled", True),
        name="feedback_counter_enabled",
    )
    position = (
        str(
            getattr(config, "feedback_position", "sidebar") or "",
        )
        .strip()
        .lower()
    )
    if position not in POSITIONS:
        raise FeedbackConfigError(
            f"feedback_position must be one of {sorted(POSITIONS)}",
        )
    fallback = (
        str(getattr(config, "feedback_position_fallback", "main-bottom") or "")
        .strip()
        .lower()
    )
    if fallback not in FALLBACKS:
        raise FeedbackConfigError(
            f"feedback_position_fallback must be one of {sorted(FALLBACKS)}",
        )
    counter_source = (
        str(getattr(config, "feedback_counter_source", "embedded") or "")
        .strip()
        .lower()
    )
    buttons_ratings = validate_buttons_ratings(
        getattr(config, "feedback_buttons_ratings", None)
    )
    if counter_source not in COUNTER_SOURCES:
        raise FeedbackConfigError(
            "feedback_counter_source must be 'embedded' or 'none'; live page-view fetches are intentionally unsupported",
        )
    site_id = _plain_string(
        getattr(config, "feedback_site_id", ""),
        name="feedback_site_id",
        maximum=96,
        empty=False,
    )

    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?", site_id):
        raise FeedbackConfigError("feedback_site_id must be a stable ASCII identifier")
    endpoint = resolve_endpoint(config)
    page_revision = _page_revision(getattr(config, "feedback_page_revision", ""))
    channel = _channel(config, required=page_enabled_flag)
    if page_enabled_flag and not (quick_enabled or detailed_enabled):
        raise FeedbackConfigError(
            "enabled page feedback requires quick and/or detailed interaction"
        )
    if page_enabled_flag and (quick_enabled or detailed_enabled) and not endpoint:
        raise FeedbackConfigError(
            "enabled interactive page feedback requires an explicit feedback_endpoint"
        )
    include = validate_patterns(
        getattr(config, "feedback_include", ["**"]),
        name="feedback_include",
        default=("**",),
    )
    exclude = validate_patterns(
        getattr(config, "feedback_exclude", list(DEFAULT_EXCLUDE)),
        name="feedback_exclude",
        default=DEFAULT_EXCLUDE,
    )
    sidebar = _validate_selectors(
        getattr(config, "feedback_sidebar_selectors", None),
        name="feedback_sidebar_selectors",
        default=DEFAULT_SIDEBAR_SELECTORS,
    )
    main = _validate_selectors(
        getattr(config, "feedback_main_selectors", None),
        name="feedback_main_selectors",
        default=DEFAULT_MAIN_SELECTORS,
    )
    return {
        "page_enabled": page_enabled_flag,
        "page_main": page_main,
        "quick_enabled": quick_enabled,
        "detailed_enabled": detailed_enabled,
        "comment_enabled": comment_enabled,
        "contributor_enabled": contributor_enabled,
        "counter_enabled": counter_enabled,
        "page_revision": page_revision,
        "position": position,
        "fallback": fallback,
        "counter_source": counter_source,
        "buttons_ratings": buttons_ratings,
        "site_id": site_id,
        "channel": channel,
        "endpoint": endpoint,
        "include": include,
        "exclude": exclude,
        "sidebar_selectors": sidebar,
        "main_selectors": main,
    }


_EVENTS_DIR_FIELDS = ("{site_id}", "{channel}")


def resolve_events_dir(
    configured: Any,
    *,
    site_id: str,
    channel: str,
    source_root: str | Path | None,
) -> Path | None:
    """
    Resolve ``feedback_events_dir`` to the folder of stored event files.

    Parameters
    ----------
    configured : str
        ``feedback_events_dir``: a folder relative to the documentation
        source directory, which may use ``{site_id}`` and ``{channel}``, for
        example ``"_feedback/{channel}"``. Blank means no counters.
    site_id : str
        ``feedback_site_id``.
    channel : str
        The build's channel.
    source_root : str or pathlib.Path or None
        The documentation source directory (Sphinx ``confdir``).

    Returns
    -------
    pathlib.Path or None
        The folder (it may not exist yet), or ``None`` when blank.

    Raises
    ------
    FeedbackConfigError
        If the value uses another placeholder, is not a relative folder
        inside *source_root* under POSIX and Windows rules, leaves it through
        a symbolic link, or *source_root* is ``None``.

    Notes
    -----
    **User notes.** Point it at the folder your route stores into, as seen
    from ``conf.py``: the Scikit-Plots routes store under
    ``docs/source/_feedback/{channel}``, so ``conf.py`` in ``docs/source``
    sets ``"_feedback/{channel}"``.

    **Developer notes.** The rendered value is checked, not the template:
    site IDs and channels cannot contain ``/``, so a placeholder never adds a
    path level, but the check does not rely on that.

    Examples
    --------
    >>> resolve_events_dir("", site_id="docs", channel="dev", source_root=".") is None
    True
    >>> resolve_events_dir(
    ...     "_feedback/{channel}", site_id="docs", channel="dev", source_root="/src"
    ... ).as_posix()
    '/src/_feedback/dev'
    """
    raw = _plain_string(configured or "", name="feedback_events_dir", maximum=512)
    if not raw:
        return None
    bare = raw
    for field in _EVENTS_DIR_FIELDS:
        bare = bare.replace(field, "")
    if "{" in bare or "}" in bare:
        raise FeedbackConfigError(
            "feedback_events_dir may use only {site_id} and {channel}"
        )
    rendered = raw.replace("{site_id}", site_id).replace("{channel}", channel)
    parts = rendered.split("/")
    if (
        not is_contained_relative_path(rendered)
        or "\\" in rendered
        or any(part in {"", "."} for part in parts)
    ):
        raise FeedbackConfigError(
            "feedback_events_dir must be a relative folder inside the documentation "
            "source directory"
        )
    if source_root is None:
        raise FeedbackConfigError(
            "feedback_events_dir needs the documentation source directory"
        )
    base = Path(source_root)
    folder = base.joinpath(*parts)
    resolved_base = base.resolve()
    resolved = folder.resolve()
    if resolved != resolved_base and resolved_base not in resolved.parents:
        raise FeedbackConfigError(
            "feedback_events_dir leaves the documentation source directory "
            "through a symbolic link"
        )
    return folder
