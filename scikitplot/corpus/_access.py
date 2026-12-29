# scikitplot/corpus/_access.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
What a client of a served corpus may see, and how much of it.

A :class:`~scikitplot.corpus.SecurityFilter` decides which documents a query
may reach. :class:`AccessPolicy` decides the rest, for the clients of one
server: which fields of a document they get, whether they get its text, how
many results, how long a question may be, and whether they may read a document
by its ID.

Notes
-----
**User.** Start from one of five presets, each stricter than the one before,
and change single values:

.. code-block:: python

    from scikitplot.corpus import AccessPolicy, Eq

    policy = AccessPolicy.standard().with_overrides(
        scope=Eq("collection_id", "public"), max_results=20
    )
    server = builder.to_mcp_server(policy=policy)

:class:`AccessPolicyTemplate` makes one policy per user from one configuration.

A policy does not check who a client is. The program that runs the server does
that, and then chooses the policy.

**Developer.** Three rules hold for every policy:

*A policy only narrows.* Its ``scope`` is AND-ed with the ``security_filter``
of the index, and :meth:`AccessPolicy.combine` takes the stricter value of each
setting. Nothing in a policy can open what the index hides.

*A mistake is an error.* An unknown key, a field that does not exist, a string
such as ``"false"`` for a boolean, and a parameter without a value are refused.
None of them reads as "no limit".

*The client has no say.* No argument that a client sends reaches the policy.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from collections.abc import Iterable, Mapping
from typing import Any

from ._filters import (
    And,
    Filter,
    _check_field,
    _constant,
    _empty_operator,
    _json_scalar,
    filter_to_dict,
    validate_filter,
)

__all__ = ["AccessPolicy", "AccessPolicyTemplate", "access_policy"]

#: Settings whose value is ``True`` or ``False``.
_FLAGS = ("require_scope", "allow_text", "allow_read_by_id")
#: Settings whose value is a whole number of 1 or more, or ``None`` for no limit.
_LIMITS = ("max_results", "max_query_chars", "max_text_chars")
#: Settings that hold names of fields.
_FIELD_SETS = ("allow_fields", "deny_fields")
#: Settings that hold names, of any kind.
_NAME_SETS = (*_FIELD_SETS, "allow_match_modes")
#: The ways to search, in the order in which a client is offered them.
_MATCH_MODES = ("strict", "keyword", "semantic", "hybrid")

#: Where a document comes from and how to cite it; no file name, no metadata.
_CITATION_FIELDS = frozenset(
    {
        "act",
        "chunk_index",
        "doi",
        "isbn",
        "language",
        "page_number",
        "paragraph_index",
        "parent_doc_id",
        "scene_number",
        "section_type",
        "source_author",
        "source_date",
        "source_title",
        "source_type",
        "timecode_end",
        "timecode_start",
        "url",
    }
)


def _names(value: Any, where: str, kind: str) -> list[Any]:
    """Return ``value`` as a list, refusing one text or a mapping."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise TypeError(f"{where} must be a list of {kind}, got {type(value).__name__}")
    return list(value)


def _match_modes(value: Any, where: str) -> frozenset[str]:
    """Return ``value`` as a set of match modes, refusing an empty one."""
    names = _names(value, where, "match modes")
    unknown = [name for name in names if name not in _MATCH_MODES]
    if unknown:
        raise ValueError(
            f"{where}: unknown match mode(s) {unknown}; expected some of "
            f"{list(_MATCH_MODES)}"
        )
    if not names:
        raise ValueError(f"{where}: no match mode is left, so nobody could search")
    return frozenset(names)


def _field_names(value: Any, where: str) -> frozenset[str]:
    """Return ``value`` as a set of field names, refusing any that has no effect."""
    names = frozenset(
        _check_field(name, where) for name in _names(value, where, "field names")
    )
    texts = sorted(names & {"normalized_text", "raw_text", "text"})
    if texts:
        raise ValueError(f"{where}: {texts} is the text; use allow_text for it")
    return names


def _checked_limit(value: Any, where: str) -> int:
    """Return ``value`` if it is a whole number of 1 or more."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where} must be an int or None, got {value!r}")
    if value < 1:
        raise ValueError(f"{where} must be >= 1, got {value}")
    return value


def _checked_scope(value: Any, where: str) -> Filter:
    """Return ``value`` as a frozen filter, refusing an operator without a clause."""
    scope = validate_filter(dict(value) if isinstance(value, Mapping) else value)
    empty = _empty_operator(scope)
    if empty:
        raise ValueError(
            f"{where} has an empty {empty!r} (an empty 'and' admits every document, "
            "an empty 'or' none); name the clauses, or give no scope"
        )
    return scope


@dataclasses.dataclass(frozen=True)
class AccessPolicy:
    """
    What the clients of one corpus server may see, and how much of it.

    Parameters
    ----------
    name : str, optional
        Label for logs. It has no effect.
    scope : Filter, mapping or None, optional
        The documents that a client may reach: a filter expression or its JSON
        form. It is AND-ed with the ``security_filter`` of the index. ``None``
        adds nothing to that filter. An ``and`` or ``or`` without a clause is
        refused.
    require_scope : bool, optional
        Refuse to serve an index if neither the policy has a ``scope`` nor the
        index a ``security_filter``. One that admits every document, because
        a list in it is empty, does not count.
    allow_fields : iterable of str or None, optional
        The only fields that a client gets, beside the ID: a field of
        :class:`~scikitplot.corpus.CorpusDocument`, or ``"metadata.<key>"`` for
        one key of its metadata. ``None`` gives every field.
    deny_fields : iterable of str, optional
        Fields that a client never gets, whatever else allows them.
    allow_text : bool, optional
        Whether a client gets the text of a document. If not, its title or ID
        stands in the place of the text.
    allow_read_by_id : bool, optional
        Whether a client may read one document by its ID. If not, no ID is
        found.
    allow_match_modes : iterable of str or None, optional
        The ways in which a client may search: ``"strict"``, ``"keyword"``,
        ``"semantic"``, ``"hybrid"``. ``None`` allows all. ``"strict"`` finds
        parts of words, so with it a client can guess a hidden text letter by
        letter. A ``custom_scorer_fn`` of a
        :class:`~scikitplot.corpus.CustomRetrievalIndex` decides alone what
        fits, whatever stands here. It must not find parts of words either if
        a text is secret.
    max_results : int or None, optional
        The largest number of results of one search. A larger wish gets this
        number.
    max_query_chars : int or None, optional
        The longest question, in characters. A longer one is refused.
    max_text_chars : int or None, optional
        The longest text of one document, in characters. A longer one is cut,
        and the result says ``"truncated": True``.

    Raises
    ------
    TypeError, ValueError
        If a value is not of its kind, or names a field that does not exist.

    See Also
    --------
    AccessPolicyTemplate : One policy per user from one configuration.
    scikitplot.corpus.SecurityFilter : The scope that is bound to an index.

    Notes
    -----
    **User.** The presets, from the lightest to the strictest:

    ``open``
        No limit. This is the default of a server.
    ``relaxed``
        No name of a file. At most 100 results and questions of 10,000
        characters.
    ``standard``
        Only the fields to cite a document, and no other metadata. At most 50
        results, questions of 2,000 and texts of 8,000 characters.
    ``strict``
        A scope is needed. Only title and page, no reading by ID, and no
        search for parts of words. At most 10 results, questions of 1,000 and
        texts of 2,000 characters.
    ``locked``
        As ``strict``, and without the text: a client learns which documents
        fit. Whole words can still be guessed, because a search tells whether
        a document has a word. Do not serve a document whose words are secret.

    A limit holds for one request. A client who asks many questions can still
    collect many texts, so count the requests in the program that runs the
    server.

    Examples
    --------
    >>> from scikitplot.corpus import AccessPolicy
    >>> AccessPolicy.standard().max_results
    50
    >>> policy = AccessPolicy.from_config({"preset": "standard", "max_results": 5})
    >>> policy.max_results, policy.max_query_chars
    (5, 2000)
    >>> AccessPolicy.relaxed().combine(policy).max_results
    5
    """

    name: str = "custom"
    scope: Filter | Mapping[str, Any] | None = None
    require_scope: bool = False
    allow_fields: Iterable[str] | None = None
    deny_fields: Iterable[str] = ()
    allow_text: bool = True
    allow_read_by_id: bool = True
    allow_match_modes: Iterable[str] | None = None
    max_results: int | None = None
    max_query_chars: int | None = None
    max_text_chars: int | None = None

    def __post_init__(self) -> None:
        """Check every value, and freeze the scope and all names."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("AccessPolicy.name must be a non-empty string")
        for key in _FLAGS:
            if not isinstance(getattr(self, key), bool):
                raise TypeError(
                    f"AccessPolicy.{key} must be a bool, got {getattr(self, key)!r}"
                )
        checks = {
            "scope": _checked_scope,
            "allow_fields": _field_names,
            "allow_match_modes": _match_modes,
            **dict.fromkeys(_LIMITS, _checked_limit),
        }
        for key, check in checks.items():
            value = getattr(self, key)
            if value is not None:
                object.__setattr__(self, key, check(value, f"AccessPolicy.{key}"))
        denied = _field_names(self.deny_fields, "AccessPolicy.deny_fields")
        object.__setattr__(self, "deny_fields", denied)
        if "doc_id" in self.deny_fields:
            raise ValueError(
                "AccessPolicy.deny_fields: 'doc_id' is the name of a result and "
                "cannot be hidden"
            )

    # ------------------------------------------------------------------
    # Presets
    # ------------------------------------------------------------------

    @classmethod
    def open(cls) -> AccessPolicy:
        """Return the policy without any limit."""
        return cls(name="open")

    @classmethod
    def relaxed(cls) -> AccessPolicy:
        """Return a light policy: no name of a file, and wide limits."""
        return cls(
            name="relaxed",
            deny_fields=("input_path",),
            max_results=100,
            max_query_chars=10_000,
        )

    @classmethod
    def standard(cls) -> AccessPolicy:
        """Return a policy for known users: only the fields to cite a document."""
        return cls(
            name="standard",
            allow_fields=_CITATION_FIELDS,
            deny_fields=("input_path",),
            max_results=50,
            max_query_chars=2_000,
            max_text_chars=8_000,
        )

    @classmethod
    def strict(cls) -> AccessPolicy:
        """Return a policy that needs a scope and gives short texts."""
        return cls(
            name="strict",
            require_scope=True,
            allow_fields=("source_title", "page_number"),
            deny_fields=("input_path",),
            allow_read_by_id=False,
            allow_match_modes=("keyword", "semantic", "hybrid"),
            max_results=10,
            max_query_chars=1_000,
            max_text_chars=2_000,
        )

    @classmethod
    def locked(cls) -> AccessPolicy:
        """Return the strictest policy: which documents fit, without the text."""
        return dataclasses.replace(cls.strict(), name="locked", allow_text=False)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> AccessPolicy:
        """
        Build a policy from JSON or YAML data.

        Parameters
        ----------
        config : mapping
            The settings of the policy, and optionally ``"preset"``: the name
            of the preset whose values hold where ``config`` gives none.

        Returns
        -------
        AccessPolicy
            ``AccessPolicy.from_config(policy.to_dict()) == policy`` for every
            policy.

        Raises
        ------
        TypeError, ValueError
            If ``config`` is not a mapping, has an unknown key or preset, or a
            value is refused.
        """
        if not isinstance(config, Mapping):
            raise TypeError("AccessPolicy config must be a mapping")
        changes = dict(config)
        return _preset(changes.pop("preset", "open")).with_overrides(**changes)

    def with_overrides(self, **changes: Any) -> AccessPolicy:
        """
        Return a copy with some settings changed.

        Parameters
        ----------
        **changes
            The new values. ``None`` is a value too, and takes a limit away.

        Returns
        -------
        AccessPolicy
            If ``changes`` gives no ``name``, a changed policy is named
            ``"<name>+custom"``.

        Raises
        ------
        TypeError, ValueError
            If a setting is unknown or its value is refused.
        """
        known = [f.name for f in dataclasses.fields(self)]
        unknown = sorted(set(changes) - set(known))
        if unknown:
            raise ValueError(
                f"unknown AccessPolicy setting(s) {unknown}; expected some of {known}"
            )
        changed = dataclasses.replace(self, **changes)
        if "name" in changes or changed == self or self.name.endswith("+custom"):
            return changed
        return dataclasses.replace(changed, name=f"{self.name}+custom")

    def to_dict(self) -> dict[str, Any]:
        """Return every setting as JSON data, all names sorted."""
        data = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        if self.scope is not None:
            data["scope"] = filter_to_dict(self.scope)
        for key in _NAME_SETS:
            if data[key] is not None:
                data[key] = sorted(data[key])
        return data

    # ------------------------------------------------------------------
    # Decisions
    # ------------------------------------------------------------------

    def combine(self, other: AccessPolicy) -> AccessPolicy:
        """
        Return the policy that allows only what both allow.

        Parameters
        ----------
        other : AccessPolicy
            The second policy. The order of the two does not matter for what
            the result allows.

        Returns
        -------
        AccessPolicy
            Both scopes together, the fields that both allow, and the smaller
            of two limits.

        Raises
        ------
        ValueError
            If there is no match mode that both allow.
        """
        if not isinstance(other, AccessPolicy):
            raise TypeError(
                f"combine() needs an AccessPolicy, got {type(other).__name__}"
            )
        pair = (self, other)
        scopes = [p.scope for p in pair if p.scope is not None]
        if len(scopes) == len(pair) and scopes[0] != scopes[1]:
            scopes = [And(*scopes)]
        allowed = [p.allow_fields for p in pair if p.allow_fields is not None]
        modes = [p.allow_match_modes for p in pair if p.allow_match_modes is not None]
        limits = {}
        for key in _LIMITS:
            values = [getattr(p, key) for p in pair if getattr(p, key) is not None]
            limits[key] = min(values) if values else None
        return AccessPolicy(
            name=" & ".join(dict.fromkeys(p.name for p in pair)),
            scope=scopes[0] if scopes else None,
            require_scope=self.require_scope or other.require_scope,
            allow_fields=frozenset.intersection(*allowed) if allowed else None,
            deny_fields=self.deny_fields | other.deny_fields,
            allow_text=self.allow_text and other.allow_text,
            allow_read_by_id=self.allow_read_by_id and other.allow_read_by_id,
            allow_match_modes=frozenset.intersection(*modes) if modes else None,
            **limits,
        )

    def allows_field(self, field: str) -> bool:
        """
        Whether a client gets a field of a document.

        Parameters
        ----------
        field : str
            A field of :class:`~scikitplot.corpus.CorpusDocument`, or
            ``"metadata.<key>"``. A key of the metadata with the name of a
            denied field is denied too.

        Returns
        -------
        bool
            Always ``True`` for ``"doc_id"``.
        """
        if field == "doc_id":
            return True
        if field in self.deny_fields or field.split(".", 1)[-1] in self.deny_fields:
            return False
        return self.allow_fields is None or field in self.allow_fields

    def allows_match_mode(self, mode: str) -> bool:
        """Whether a client may search with this match mode."""
        # A client may send anything, also what has no hash: compare one by one.
        return self.allow_match_modes is None or mode in tuple(self.allow_match_modes)

    def _offered_match_modes(self) -> list[str]:
        """Return the match modes that a client is offered."""
        return [mode for mode in _MATCH_MODES if self.allows_match_mode(mode)]

    def _default_match_mode(self) -> str:
        """Return the match mode of a client who names none."""
        offered = self._offered_match_modes()
        return "hybrid" if "hybrid" in offered else offered[0]

    def _lacks_scope(self, security_filter: Any) -> bool:
        """Whether the policy needs a scope and neither filter is one."""
        if not self.require_scope:
            return False
        bound = getattr(security_filter, "expression", None)
        return all(e is None or _constant(e) is True for e in (self.scope, bound))


def _preset(name: Any) -> AccessPolicy:
    """Return the preset with this name."""
    presets = {
        "open": AccessPolicy.open,
        "relaxed": AccessPolicy.relaxed,
        "standard": AccessPolicy.standard,
        "strict": AccessPolicy.strict,
        "locked": AccessPolicy.locked,
    }
    key = name.strip().lower() if isinstance(name, str) else None
    if key not in presets:
        raise ValueError(
            f"unknown AccessPolicy preset {name!r}; expected one of {list(presets)}"
        )
    return presets[key]()


def access_policy(
    value: AccessPolicy | str | Mapping[str, Any] | None,
) -> AccessPolicy:
    """
    Return the policy that an object, a name of a preset or a mapping stands for.

    Parameters
    ----------
    value : AccessPolicy, str, mapping or None
        ``None`` stands for the preset ``open``.

    Returns
    -------
    AccessPolicy

    Raises
    ------
    TypeError, ValueError
        If ``value`` stands for no policy.

    Examples
    --------
    >>> from scikitplot.corpus import access_policy
    >>> access_policy("strict").require_scope
    True
    """
    if value is None:
        return AccessPolicy.open()
    if isinstance(value, AccessPolicy):
        return value
    if isinstance(value, Mapping):
        return AccessPolicy.from_config(value)
    if isinstance(value, str):
        return _preset(value)
    raise TypeError(
        "an access policy must be an AccessPolicy, the name of a preset, a "
        f"mapping or None, got {type(value).__name__}"
    )


# ---------------------------------------------------------------------------
# Template: one policy per user from one configuration
# ---------------------------------------------------------------------------

_PARAMETER = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
#: These decide what a policy means, so a value from outside never sets them.
_FIXED_KEYS = frozenset({"op", "field", "preset", "scope", "args", "arg"})


def _parameter(text: str, where: str) -> str | None:
    """Return the name of the parameter that ``text`` stands for, or ``None``."""
    if not text.startswith("$") or text.startswith("$$"):
        return None
    match = _PARAMETER.fullmatch(text)
    if match is None:
        raise ValueError(
            f"{where}: {text!r} is not the name of a parameter; write '$$' for a "
            "text that begins with '$'"
        )
    return match.group(1)


def _filled(node: Any, value_of: Any, where: str = "config", key: str = "") -> Any:
    """Return a copy of ``node`` with ``value_of(name, key, whole)`` for parameters."""
    if isinstance(node, Mapping):
        return {
            k: _filled(v, value_of, f"{where}.{k}", str(k)) for k, v in node.items()
        }
    if isinstance(node, (list, tuple)):
        return [
            _filled(v, lambda n, k, _: value_of(n, k, False), f"{where}[{i}]", key)
            for i, v in enumerate(node)
        ]
    if not isinstance(node, str):
        return node
    name = _parameter(node, where)
    if name is None:
        return node[1:] if node.startswith("$$") else node
    if key in _FIXED_KEYS:
        raise ValueError(f"{where}: a parameter cannot stand here")
    return value_of(name, key, True)


def _bound_value(value: Any, where: str) -> Any:
    """Return a value from outside: one JSON scalar or a flat list, never ``None``."""
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_bound_scalar(item, where) for item in value]
    return _bound_scalar(value, where)


def _bound_scalar(value: Any, where: str) -> Any:
    """Return one JSON scalar from outside, refusing ``None``."""
    if value is None:
        raise ValueError(f"{where}: None is no value")
    return _json_scalar(value, where)


def _sample(_name: str, key: str, whole: bool) -> Any:
    """Return a value that is right at this place, to check a template early."""
    if key in _LIMITS:
        return 1
    if key in _FLAGS:
        return True
    text = "source_title" if key in _FIELD_SETS else "keyword"
    return [text] if whole and key in ("values", *_NAME_SETS) else text


class AccessPolicyTemplate:
    """
    A configuration with parameters, from which each user gets a policy.

    Parameters
    ----------
    config : mapping
        As for :meth:`AccessPolicy.from_config`. A string ``"$name"`` stands
        for the value of the parameter ``name``. A text that begins with a
        dollar sign is written with two of them.

    Raises
    ------
    TypeError, ValueError
        If ``config`` would be refused for every value, or a parameter stands
        where the meaning of the policy is decided: an ``op``, a ``field``, a
        ``preset`` or a whole filter.

    See Also
    --------
    AccessPolicy : The policy that :meth:`bind` returns.

    Notes
    -----
    **User.** Take the values from your own login, never from the request. An
    empty list is a value: with ``"in"`` no document fits, with ``"not_in"``
    every one does. So write scopes with ``"in"``. A policy that needs a scope
    does not take such a ``"not_in"`` for one.

    **Developer.** A value takes the place of a whole string and is never
    written into one, so it cannot change the shape of a filter.

    Examples
    --------
    >>> from scikitplot.corpus import AccessPolicyTemplate
    >>> template = AccessPolicyTemplate(
    ...     {
    ...         "preset": "standard",
    ...         "scope": {"op": "in", "field": "collection_id", "values": "$teams"},
    ...     }
    ... )
    >>> template.parameters
    ('teams',)
    >>> template.bind(teams=["red", "blue"]).scope
    In(field='collection_id', values=('red', 'blue'))
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("AccessPolicyTemplate config must be a mapping")
        names: list[str] = []

        def note(name: str, key: str, whole: bool) -> Any:
            names.append(name)
            return _sample(name, key, whole)

        AccessPolicy.from_config(_filled(config, note))
        #: Names of the parameters, sorted.
        self.parameters: tuple[str, ...] = tuple(sorted(set(names)))
        # A copy, so that a later change of ``config`` changes no policy.
        self._config = copy.deepcopy(dict(config))

    def bind(self, **values: Any) -> AccessPolicy:
        """
        Return the policy for these values.

        Parameters
        ----------
        **values
            One value for each parameter: a string, a number, a bool, or a
            flat list of these.

        Returns
        -------
        AccessPolicy

        Raises
        ------
        TypeError, ValueError
            If a parameter has no value or ``None``, a name is unknown, or the
            policy refuses a value.
        """
        missing = sorted(set(self.parameters) - set(values))
        unknown = sorted(set(values) - set(self.parameters))
        if missing or unknown:
            raise ValueError(
                f"AccessPolicyTemplate.bind(): no value for {missing}, unknown "
                f"{unknown}; the parameters are {list(self.parameters)}"
            )
        checked = {k: _bound_value(v, f"parameter {k!r}") for k, v in values.items()}
        return AccessPolicy.from_config(
            _filled(self._config, lambda name, _key, _whole: checked[name])
        )

    def __repr__(self) -> str:
        """Return ``AccessPolicyTemplate(parameters=...)``."""
        return f"AccessPolicyTemplate(parameters={self.parameters!r})"
