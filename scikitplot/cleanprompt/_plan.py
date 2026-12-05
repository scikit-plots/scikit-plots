"""
A fluent, immutable plan: which packs, which formats, which rules.

This is cleanprompt's counterpart to ``FluentCorpus``. A plan is data: it
names a selection and never touches a file. :meth:`FluentCleanPrompt.materialize`
turns it into a :class:`~scikitplot.cleanprompt._runtime.Cleaner`, which does.

Notes
-----
**User notes.** Build it in whatever order reads best; it means the same thing
either way::

    from scikitplot.cleanprompt import FluentCleanPrompt

    cleaner = (
        FluentCleanPrompt()
        .packs("patient", "pandas")  # or "all", or "auto"
        .formats("ipynb", "csv", ".env")  # names or extensions
        .custom("hr_pack.yaml")  # your own definitions
        .style("placeholder")
        .infer_roles()
        .materialize()
    )

    for item in cleaner.encode_tree("project/"):
        print(item.status, item.relative)

Three selection modes cover what people ask for: ``packs("all")`` for
everything, ``packs("addressbook")`` for one domain, and any combination.
``packs("auto")`` lets each file's format choose, which is the default.

**Developer notes — the rules that make a plan trustworthy.**

*Immutable.* Every setter returns a new object; a plan handed to two
cleaners cannot be changed under either.

*Setting twice is an error by default.* ``.packs("a").packs("b")`` is almost
always a mistake — two cells of a notebook that each thought they were in
charge — so it raises unless ``conflict='replace'`` or ``conflict='extend'``
says what was meant. That is corpus's rule, kept for the same reason.

*Validated before it runs.* :meth:`FluentCleanPrompt.validate` returns every
problem at once — unknown pack, unknown format, unknown role, a custom file
that does not load — and :meth:`FluentCleanPrompt.build` raises with all of
them. Nothing about a plan is discovered for the first time halfway through a
directory.

*Fingerprinted by content* (invariant ``I12``). The digest covers the
selection *and* the definitions it resolves to, so editing a pack changes the
fingerprint of every plan that uses it, while reordering ``.packs()``
arguments does not.

See Also
--------
scikitplot.cleanprompt._runtime : The cleaner a plan materializes into.
scikitplot.cleanprompt._catalog : Where selections are resolved.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._capabilities import require
from ._catalog import ALL, AUTO, NONE, Catalog, builtin_catalog, canonical
from ._engines import CANONICAL_LABELS, ENGINE_MODES
from ._exceptions import CapabilityError, CleanPromptError, PatternError, PolicyError
from ._pattern_risk import PATTERN_RISK_MODES, pack_findings, resolve_pattern_risk
from ._pattern_timeout import bounded_compile, check_seconds, resolve_pattern_timeout
from ._patterns import PATTERNS
from ._policy import PROFILES, _normalise_actions
from ._schema import ROLES
from ._surrogates import STYLES

if TYPE_CHECKING:
    import os

__all__ = [
    "KEEPABLE",
    "PLAN_SCHEMA",
    "CleanPlan",
    "FluentCleanPrompt",
    "load_plan",
    "plan_from_dict",
    "save_plan",
]

#: Version of the plan-file layout written by :func:`save_plan`.
PLAN_SCHEMA = 1

#: Parts of an artefact removed unless kept.
KEEPABLE = ("figures", "outputs", "paths")

_CONFLICTS = ("error", "replace", "extend")


@dataclass(frozen=True)
class CleanPlan:
    """
    Everything a cleaner needs to know, and nothing it discovers.

    Parameters
    ----------
    packs : tuple of str
        Pack names, or one of ``('all',)``, ``('auto',)``, ``('none',)``.
    formats : tuple of str
        Format names or extensions, or ``('all',)``.
    custom : tuple of str
        Paths of custom definition files.
    conflict : {'error', 'replace'}
        How custom definitions treat a built-in of the same name.
    profile : str or None
        A core-pattern profile: ``'minimal'``, ``'balanced'`` or ``'strict'``.
    core : bool
        Whether the built-in structural patterns run at all.
    style : str
        ``'placeholder'`` or ``'surrogate'``.
    keep : tuple of str
        Artefact parts to send rather than remove.
    roles : tuple of (str, str)
        Declared column roles.
    infer_roles : bool
        Whether to guess column roles from names.
    ner : str
        Entity engine mode; ``'none'`` for no entity detection.
    language : str
        Language for entity detection.
    hide : tuple of str
        Literal terms to hide.
    allow : tuple of str
        Literal terms never to hide.
    remember : bool
        Once a value is hidden, hide it wherever it appears later — in prose,
        in another file, in the next turn — not only where a pattern or field
        rule finds it again.
    pattern_risk : {'warn', 'ignore', 'refuse'} or None
        What a custom pattern with a catastrophic-backtracking shape does.
        ``None`` (default) defers to ``CLEANPROMPT_PATTERN_RISK``, else
        ``'warn'``. Pin ``'refuse'`` in a team plan file to make the check a
        gate.
    pattern_timeout : float or None
        Seconds each document may spend in the patterns of custom packs
        (:mod:`~scikitplot.cleanprompt._pattern_timeout`). ``None`` (default)
        defers to ``CLEANPROMPT_PATTERN_TIMEOUT``, else no limit. Needs the
        ``timeout`` tier (the ``regex`` package) when the plan has custom
        packs.
    actions : tuple of (str, str)
        What happens to each kind once detected: ``tokenize``, ``surrogate``,
        ``report`` or ``block`` (:class:`~._policy.Action`). A kind not listed
        follows ``style``. Empty (default) changes nothing.
    surrogates : str or None
        Path of a custom surrogate set
        (:mod:`~scikitplot.cleanprompt._surrogate_sets`) whose names replace
        the built-in ones. Requires ``style='surrogate'``. The set's identity
        joins the fingerprint, so editing the set file makes a saved plan
        stale.

    Notes
    -----
    **Developer notes.** Tuples, never lists or sets, so a plan is hashable and
    its canonical form does not depend on iteration order: every collection is
    sorted when it enters, by :class:`FluentCleanPrompt`.

    ``pattern_risk``, ``pattern_timeout`` and ``surrogates`` are left out of
    :meth:`as_dict` while they are ``None``, and ``actions`` while it is
    empty, so every plan saved before the fields existed keeps its
    fingerprint (``I12``): adding a setting must not invalidate approved plan
    files.
    """

    packs: tuple[str, ...] = (AUTO,)
    formats: tuple[str, ...] = (ALL,)
    custom: tuple[str, ...] = ()
    conflict: str = "error"
    profile: str | None = None
    core: bool = True
    style: str = "placeholder"
    keep: tuple[str, ...] = ()
    roles: tuple[tuple[str, str], ...] = ()
    infer_roles: bool = False
    ner: str = NONE
    language: str = "en"
    hide: tuple[str, ...] = ()
    allow: tuple[str, ...] = ()
    remember: bool = True
    pattern_risk: str | None = None
    pattern_timeout: float | None = None
    actions: tuple[tuple[str, str], ...] = ()
    surrogates: str | None = None
    configured: tuple[str, ...] = field(default=(), compare=False)

    def as_dict(self) -> dict[str, Any]:
        """
        Return the plan as plain data.

        Returns
        -------
        dict
            JSON-safe. ``configured`` is left out: it records how the plan was
            built, not what it means. ``pattern_risk``, ``pattern_timeout``
            and ``surrogates`` are left out while they are ``None``.
        """
        out = {}
        for item in fields(self):
            if item.name == "configured":
                continue
            if item.name in _OMITTED_WHEN_NONE and getattr(self, item.name) is None:
                continue
            value = getattr(self, item.name)
            if item.name == "actions":
                if value:
                    out["actions"] = dict(value)
                continue
            out[item.name] = (
                [list(pair) for pair in value]
                if item.name == "roles"
                else (list(value) if isinstance(value, tuple) else value)
            )
        return out

    def packs_selection(self) -> str | tuple[str, ...]:
        """Return ``packs`` in the form :meth:`Catalog.resolve_packs` takes."""
        return (
            self.packs[0]
            if len(self.packs) == 1 and self.packs[0] in (ALL, AUTO, NONE)
            else self.packs
        )

    def formats_selection(self) -> str | tuple[str, ...]:
        """Return ``formats`` in the form :meth:`Catalog.resolve_formats` takes."""
        return (
            self.formats[0]
            if len(self.formats) == 1 and self.formats[0] in (ALL, NONE)
            else self.formats
        )

    def catalog(self) -> Catalog:
        """
        Return the catalog this plan resolves against.

        Returns
        -------
        Catalog
            The built-ins, with the plan's custom definitions merged in.
        """
        if not self.custom:
            return builtin_catalog()
        from ._custom import with_custom  # ruff: ignore[import-outside-top-level]

        # The plan applies its own pattern-risk mode (validate refuses, the
        # cleaner warns once); loading here stays silent so validating,
        # fingerprinting and materialising do not each warn again.
        return with_custom(self.custom, conflict=self.conflict, pattern_risk="ignore")

    def surrogate_set(self):
        """
        Return the plan's custom surrogate set, loaded and validated, or None.

        Returns
        -------
        SurrogateSet or None
            ``None`` when the plan names no set.

        Raises
        ------
        PackError
            If the set document is invalid.
        CleanPromptError
            If the file is missing, too large, or of an unknown type.
        """
        if self.surrogates is None:
            return None
        from ._surrogate_sets import (  # ruff: ignore[import-outside-top-level]
            load_surrogate_set,
        )

        return load_surrogate_set(self.surrogates)

    def pattern_findings(self) -> list:
        """
        Return every pattern-risk finding in this plan's custom packs.

        Returns
        -------
        list of PackFinding
            Accepted findings included (``accepted`` set), so a review can
            list what was waived. Built-in packs are proven clean by the test
            suite and are not analysed.
        """
        if not self.custom:
            return []
        return pack_findings(self.catalog().packs.values())

    def pattern_risk_mode(self) -> str:
        """
        Return the pattern-risk mode in force for this plan.

        Returns
        -------
        str
            ``pattern_risk`` when set, else ``CLEANPROMPT_PATTERN_RISK``, else
            ``'warn'``.

        Raises
        ------
        ValueError
            If the mode, set or from the environment, is not a known one.
        """
        return resolve_pattern_risk(self.pattern_risk)

    def pattern_timeout_seconds(self) -> float | None:
        """
        Return the custom-pattern time limit in force for this plan.

        Returns
        -------
        float or None
            ``pattern_timeout`` when set, else ``CLEANPROMPT_PATTERN_TIMEOUT``,
            else ``None`` (no limit).

        Raises
        ------
        ValueError
            If the limit, set or from the environment, is not a positive
            number of seconds.
        """
        return resolve_pattern_timeout(self.pattern_timeout)

    def validate(self) -> list[str]:  # ruff: ignore[too-many-branches]
        """
        Return every problem with this plan, without raising.

        Returns
        -------
        list of str
            Empty when the plan can be materialized.
        """
        problems: list[str] = []
        if self.conflict not in ("error", "replace"):
            problems.append(f"conflict: {self.conflict!r} must be 'error' or 'replace'")
        if self.profile is not None and self.profile not in PROFILES:
            problems.append(
                f"profile: {self.profile!r} is not one of {', '.join(sorted(PROFILES))}"
            )
        if self.style not in STYLES:
            problems.append(f"style: {self.style!r} is not one of {', '.join(STYLES)}")
        problems.extend(
            f"keep: {part!r} is not one of {', '.join(KEEPABLE)}"
            for part in self.keep
            if part not in KEEPABLE
        )
        for column, role in self.roles:
            if role not in ROLES:
                problems.append(f"roles: {column!r} has unknown role {role!r}")
        if self.ner not in (*ENGINE_MODES, NONE):
            problems.append(
                f"ner: {self.ner!r} is not one of {', '.join(ENGINE_MODES)}"
            )
        if self.surrogates is not None:
            if self.style != "surrogate":
                problems.append(
                    f"surrogates: {self.surrogates!r} needs style 'surrogate' "
                    f"(the plan's style is {self.style!r})"
                )
            try:
                self.surrogate_set()
            except CleanPromptError as exc:
                problems.append(f"surrogates: {exc}")
        try:
            mode = self.pattern_risk_mode()
        except ValueError as exc:
            problems.append(f"pattern_risk: {exc}")
            mode = None
        try:
            seconds = self.pattern_timeout_seconds()
        except ValueError as exc:
            problems.append(f"pattern_timeout: {exc}")
            seconds = None
        try:
            catalog = self.catalog()
        except CleanPromptError as exc:
            problems.append(f"custom: {exc}")
            return problems
        if seconds is not None and self.custom:
            problems.extend(
                f"pattern_timeout: {line}" for line in _unbounded(catalog, self.custom)
            )
        problems.extend(action_problems(self.actions, _known_kinds(catalog)))
        if mode == "refuse" and self.custom:
            from ._pattern_risk import (  # ruff: ignore[import-outside-top-level]
                refusal_lines,
            )

            open_findings = [
                item
                for item in pack_findings(catalog.packs.values())
                if item.accepted is None
            ]
            if open_findings:
                problems.extend(
                    f"pattern_risk: {line}" for line in refusal_lines(open_findings)
                )
        try:
            formats = catalog.resolve_formats(self.formats_selection())
        except CleanPromptError as exc:
            problems.append(f"formats: {exc}")
            formats = ()
        try:
            packs = catalog.resolve_packs(self.packs_selection(), formats=formats)
            catalog.field_index(packs)
        except CleanPromptError as exc:
            problems.append(f"packs: {exc}")
        return problems

    def fingerprint(self) -> str:
        """
        Return a digest of the selection and the definitions it resolves to.

        Returns
        -------
        str
            Hex SHA-256.

        Raises
        ------
        CleanPromptError
            If the plan does not validate.
        """
        problems = self.validate()
        if problems:
            msg = "the plan is not valid:\n" + "\n".join(f"  - {p}" for p in problems)
            raise CleanPromptError(msg)
        catalog = self.catalog()
        formats = catalog.resolve_formats(self.formats_selection())
        packs = catalog.resolve_packs(self.packs_selection(), formats=formats)
        payload = {
            "plan": self.as_dict(),
            "definitions": catalog.fingerprint(packs, formats),
            "schema": "cleanplan1",
        }
        if self.surrogates is not None:
            # The set's content, not its path: editing the file is a change.
            payload["surrogate_set"] = self.surrogate_set().identity
        return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


_BOOL_FIELDS = ("core", "infer_roles", "remember")
_TUPLE_FIELDS = ("packs", "formats", "custom", "keep", "hide", "allow")
_TEXT_FIELDS = ("conflict", "style", "ner", "language")
_OPTIONAL_TEXT_FIELDS = ("profile", "pattern_risk", "surrogates")
#: Fields :meth:`CleanPlan.as_dict` leaves out while ``None`` (``I12``).
_OMITTED_WHEN_NONE = ("pattern_risk", "pattern_timeout", "surrogates")


#: Kinds the runtime issues outside patterns, packs and entity engines.
_RUNTIME_KINDS = frozenset({"CUSTOM", "PATH", "COLUMN", "FIGURE", "OUTPUT"})


def _known_kinds(catalog: Catalog) -> frozenset[str]:
    """
    Return every kind a cleaner built from ``catalog`` can produce.

    The core patterns, every pack's patterns and fields (selected or not), the
    entity engines' labels and the runtime's own kinds.
    """
    known = set(PATTERNS) | set(CANONICAL_LABELS) | _RUNTIME_KINDS
    for pack in catalog.packs.values():
        known.update(spec.kind for spec in pack.patterns)
        known.update(spec.kind for spec in pack.fields)
    return frozenset(known)


def action_problems(
    actions: Iterable[tuple[str, str]], known: Iterable[str]
) -> list[str]:
    """
    Return why ``actions`` cannot be used where only ``known`` kinds occur.

    Parameters
    ----------
    actions : iterable of (str, str)
        Kind and action pairs.
    known : iterable of str
        Every kind the caller can produce.

    Returns
    -------
    list of str
        One line per problem; empty when the actions are usable.

    Notes
    -----
    **Developer notes (``CP-115``).** An action on a misspelt kind would do
    nothing, and ``EMIAL=block`` must not pass as a block that is in force,
    so every kind is checked against what the caller can actually produce.
    """
    actions = tuple(actions)
    if not actions:
        return []
    try:
        _normalise_actions(actions)
    except PolicyError as exc:
        return [f"actions: {exc}"]
    known = set(known)
    return [
        f"actions: unknown kind {kind!r}; known kinds are {', '.join(sorted(known))}"
        for kind, _ in actions
        if kind not in known
    ]


def _unbounded(catalog: Catalog, custom: tuple[str, ...]) -> list[str]:
    """
    Return why the custom patterns of ``catalog`` cannot run time-limited.

    Parameters
    ----------
    catalog : Catalog
        The plan's catalog.
    custom : tuple of str
        The custom files, which name the custom packs' sources.

    Returns
    -------
    list of str
        Empty when the ``timeout`` tier is usable and the time-limited engine
        compiles every custom pattern.
    """
    try:
        require("timeout")
    except CapabilityError as exc:
        return [f"{exc} (custom packs: {', '.join(custom)})"]
    found = (
        _bounded_problem(spec, pack.name)
        for pack in catalog.packs.values()
        if pack.source != "<builtin>"
        for spec in pack.patterns
    )
    return [problem for problem in found if problem is not None]


def _bounded_problem(spec: Any, pack: str) -> str | None:
    """Return why one custom pattern cannot run time-limited, or ``None``."""
    try:
        bounded_compile(spec, pack)
    except PatternError as exc:
        return str(exc)
    return None


def plan_from_dict(  # ruff: ignore[too-many-branches]
    document: Mapping[str, Any],
    source: str = "<plan>",
) -> CleanPlan:
    """
    Build a plan from plain data, refusing anything it does not understand.

    Parameters
    ----------
    document : mapping
        What :meth:`CleanPlan.as_dict` produces, optionally with ``schema``
        and ``fingerprint`` keys.
    source : str, default='<plan>'
        Named in messages.

    Returns
    -------
    CleanPlan
        Not yet validated against the catalog; see :meth:`CleanPlan.validate`.

    Raises
    ------
    CleanPromptError
        Listing every malformed or unknown key at once.
    """
    if not isinstance(document, Mapping):
        msg = f"{source}: a plan must be a mapping"
        raise CleanPromptError(msg)
    known = {item.name for item in fields(CleanPlan)} - {"configured"}
    problems = [
        f"unknown key {key!r}"
        for key in sorted(set(document) - known - {"schema", "fingerprint"})
    ]
    if document.get("schema", PLAN_SCHEMA) != PLAN_SCHEMA:
        problems.append(f"schema {document.get('schema')!r} is not {PLAN_SCHEMA}")
    values: dict[str, Any] = {}
    for key in _TUPLE_FIELDS:
        if key in document:
            raw = document[key]
            if not isinstance(raw, list) or not all(
                isinstance(item, str) and item for item in raw
            ):
                problems.append(f"{key}: must be a list of non-empty strings")
            else:
                values[key] = tuple(sorted(set(raw)))
    for key in _BOOL_FIELDS:
        if key in document:
            if not isinstance(document[key], bool):
                problems.append(f"{key}: must be true or false")
            else:
                values[key] = document[key]
    for key in _TEXT_FIELDS:
        if key in document:
            if not isinstance(document[key], str):
                problems.append(f"{key}: must be a string")
            else:
                values[key] = document[key]
    for key in _OPTIONAL_TEXT_FIELDS:
        if key in document:
            if document[key] is not None and not isinstance(document[key], str):
                problems.append(f"{key}: must be a string or null")
            else:
                values[key] = document[key]
    if "actions" in document:
        raw = document["actions"]
        if not isinstance(raw, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in raw.items()
        ):
            problems.append("actions: must be an object of kind to action")
        else:
            values["actions"] = tuple(sorted(raw.items()))
    if "pattern_timeout" in document:
        raw = document["pattern_timeout"]
        try:
            values["pattern_timeout"] = None if raw is None else check_seconds(raw)
        except ValueError as exc:
            problems.append(f"pattern_timeout: {exc}; or null")
    if values.get("pattern_risk") not in (None, *PATTERN_RISK_MODES):
        problems.append(
            f"pattern_risk: {values['pattern_risk']!r} is not one of "
            f"{', '.join(PATTERN_RISK_MODES)}"
        )
    if "roles" in document:
        raw = document["roles"]
        if not isinstance(raw, list) or not all(
            isinstance(pair, list)
            and len(pair) == 2  # ruff: ignore[magic-value-comparison]
            and all(isinstance(x, str) for x in pair)
            for pair in raw
        ):
            problems.append("roles: must be a list of [column, role] pairs")
        else:
            values["roles"] = tuple(sorted((column, role) for column, role in raw))
    if problems:
        msg = f"{source}: the plan file is not valid:\n" + "\n".join(
            f"  - {p}" for p in problems
        )
        raise CleanPromptError(msg)
    return CleanPlan(**values, configured=tuple(sorted(values)))


def save_plan(plan: CleanPlan, path: str | os.PathLike) -> str:
    """
    Write a plan, with its fingerprint, to a JSON file a team can share.

    Parameters
    ----------
    plan : CleanPlan
        Must validate.
    path : path-like
        The file to write.

    Returns
    -------
    str
        The fingerprint written.

    Raises
    ------
    CleanPromptError
        If the plan does not validate.

    Notes
    -----
    **User notes.** Commit the file. Paths of custom pack files are kept as
    written and read relative to the folder you run from, so save and use a
    plan from the project root.
    Everyone who runs with ``--plan`` gets
    the same packs, formats and rules — and if a pack those rules depend on
    changes (a new version of scikit-plots, an edited custom file), the
    fingerprint no longer matches and the run is refused until someone looks
    at the change and saves the plan again.
    """
    fingerprint = plan.fingerprint()
    document = {"schema": PLAN_SCHEMA, **plan.as_dict(), "fingerprint": fingerprint}
    Path(path).write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return fingerprint


def load_plan(path: str | os.PathLike, check: bool = True) -> CleanPlan:
    """
    Read a plan file, and refuse it if what it means has changed.

    Parameters
    ----------
    path : path-like
        A ``.json`` plan file (``.yaml`` also works with PyYAML).
    check : bool, default=True
        Compare the file's ``fingerprint``, when it has one, with the plan's
        fingerprint now.

    Returns
    -------
    CleanPlan
        Validated.

    Raises
    ------
    CleanPromptError
        If the file is malformed, the plan does not validate, or the
        definitions it resolves to have changed since it was saved.

    Notes
    -----
    **Developer notes.** The fingerprint covers the selection *and* the
    content of every pack and format it resolves to (invariant ``I12``), so
    this check is what turns "we approved this plan" into something a run can
    verify rather than assume.
    """
    from ._custom import _read  # ruff: ignore[import-outside-top-level]

    source = Path(path)
    document = _read(source)
    plan = plan_from_dict(document, source.name)
    problems = plan.validate()
    if problems:
        msg = f"{source.name}: the plan is not valid:\n" + "\n".join(
            f"  - {p}" for p in problems
        )
        raise CleanPromptError(msg)
    expected = document.get("fingerprint")
    if check and expected is not None:
        actual = plan.fingerprint()
        if expected != actual:
            msg = (
                f"{source.name}: the packs or formats this plan uses have changed since it was "
                f"saved (fingerprint {str(expected)[:12]}… is now {actual[:12]}…). Review the change, "
                "then save the plan again."
            )
            raise CleanPromptError(msg)
    return plan


def _names(values: Iterable[Any], what: str) -> tuple[str, ...]:
    """Return non-empty strings, or raise naming the bad one."""
    out = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            msg = f"{what}: every entry must be a non-empty string, got {value!r}"
            raise CleanPromptError(msg)
        out.append(value.strip())
    return tuple(out)


class FluentCleanPrompt:
    """
    Build a :class:`CleanPlan` one decision at a time.

    Parameters
    ----------
    plan : CleanPlan, optional
        Start from an existing plan. Defaults to ``packs('auto')`` over every
        format, placeholders, core patterns on, no entity engine.

    Notes
    -----
    **User notes.** Every method returns a *new* builder. Each domain may be set
    once; set it again with ``conflict='replace'`` to overwrite or
    ``conflict='extend'`` to add to it.

    Examples
    --------
    >>> plan = FluentCleanPrompt().packs("patient").formats("csv").plan()
    >>> plan.packs, plan.formats
    (('patient',), ('csv',))
    >>> FluentCleanPrompt().packs("patient").packs("finance")
    Traceback (most recent call last):
    ...
    scikitplot.cleanprompt._exceptions.CleanPromptError: packs is already set to ('patient',); pass conflict='replace' or conflict='extend'
    >>> sorted(
    ...     FluentCleanPrompt()
    ...     .packs("patient")
    ...     .packs("finance", conflict="extend")
    ...     .plan()
    ...     .packs
    ... )
    ['finance', 'patient']
    """

    __slots__ = ("_plan",)

    def __init__(self, plan: CleanPlan | None = None) -> None:
        self._plan = plan if plan is not None else CleanPlan()

    def __repr__(self) -> str:
        configured = ", ".join(self._plan.configured) or "defaults"
        return f"FluentCleanPrompt({configured})"

    def _with(
        self, domain: str, value: Any, conflict: str = "error"
    ) -> FluentCleanPrompt:
        """Return a builder with one domain set, honouring ``conflict``."""
        if conflict not in _CONFLICTS:
            msg = f"conflict must be one of {', '.join(_CONFLICTS)}, got {conflict!r}"
            raise CleanPromptError(msg)
        plan = self._plan
        if domain in plan.configured:
            if conflict == "error":
                msg = (
                    f"{domain} is already set to {getattr(plan, domain)!r}; "
                    "pass conflict='replace' or conflict='extend'"
                )
                raise CleanPromptError(msg)
            if conflict == "extend":
                current = getattr(plan, domain)
                if not isinstance(current, tuple):
                    msg = f"{domain} holds one value and cannot be extended"
                    raise CleanPromptError(msg)
                value = tuple(sorted(set(current) | set(value)))
        configured = tuple(sorted(set(plan.configured) | {domain}))
        return FluentCleanPrompt(
            replace(plan, **{domain: value}, configured=configured)
        )

    # -- selection --------------------------------------------------------

    def packs(self, *names: str, conflict: str = "error") -> FluentCleanPrompt:
        """
        Choose packs: names, or ``'all'``, ``'auto'`` or ``'none'``.

        Parameters
        ----------
        *names : str
            One or more pack names, or a single mode keyword.
        conflict : {'error', 'replace', 'extend'}, default='error'
            What to do if packs were already chosen.

        Returns
        -------
        FluentCleanPrompt
            A new builder.
        """
        return self._with(
            "packs", tuple(sorted(set(_names(names or (ALL,), "packs")))), conflict
        )

    def formats(self, *names: str, conflict: str = "error") -> FluentCleanPrompt:
        """
        Choose which formats are read: names, extensions, or ``'all'``.

        Parameters
        ----------
        *names : str
            Format names (``'csv'``), extensions (``'.env'``) or ``'all'``.
        conflict : {'error', 'replace', 'extend'}, default='error'
            What to do if formats were already chosen.

        Returns
        -------
        FluentCleanPrompt
            A new builder.
        """
        return self._with(
            "formats", tuple(sorted(set(_names(names or (ALL,), "formats")))), conflict
        )

    def custom(
        self, *paths: str, conflict: str = "error", replace_builtins: bool = False
    ) -> FluentCleanPrompt:
        """
        Add custom pack or format definitions from YAML or JSON files.

        Parameters
        ----------
        *paths : str
            Definition files.
        conflict : {'error', 'replace', 'extend'}, default='error'
            What to do if custom files were already given.
        replace_builtins : bool, default=False
            Let a custom definition replace a built-in of the same name.

        Returns
        -------
        FluentCleanPrompt
            A new builder.
        """
        builder = self._with(
            "custom", tuple(sorted(set(_names(paths, "custom")))), conflict
        )
        if replace_builtins:
            builder = builder._with("conflict", "replace", "replace")
        return builder

    # -- rules ------------------------------------------------------------

    def profile(self, name: str, conflict: str = "error") -> FluentCleanPrompt:
        """Choose the core-pattern profile: ``minimal``, ``balanced`` or ``strict``."""
        return self._with("profile", name, conflict)

    def core(self, enabled: bool = True, conflict: str = "error") -> FluentCleanPrompt:
        """Turn the built-in structural patterns on or off."""
        return self._with("core", bool(enabled), conflict)

    def style(self, name: str, conflict: str = "error") -> FluentCleanPrompt:
        """Choose ``placeholder`` (``[EMAIL-1]``) or ``surrogate`` stand-ins."""
        return self._with("style", name, conflict)

    def keep(self, *parts: str, conflict: str = "error") -> FluentCleanPrompt:
        """Send artefact parts removed by default: ``outputs``, ``figures``, ``paths``."""
        return self._with("keep", tuple(sorted(set(_names(parts, "keep")))), conflict)

    def roles(
        self,
        mapping: Mapping[str, str] | None = None,
        conflict: str = "error",
        **named: str,
    ) -> FluentCleanPrompt:
        """Declare column roles, e.g. ``roles(churned="target")``."""
        merged = dict(mapping or {})
        merged.update(named)
        return self._with("roles", tuple(sorted(merged.items())), conflict)

    def infer_roles(
        self, enabled: bool = True, conflict: str = "error"
    ) -> FluentCleanPrompt:
        """Guess column roles from their names; reported as inferred."""
        return self._with("infer_roles", bool(enabled), conflict)

    def ner(
        self, engine: str = "auto", language: str = "en", conflict: str = "error"
    ) -> FluentCleanPrompt:
        """Turn on entity detection with ``auto``, ``spacy``, ``nltk`` or ``both``."""
        return self._with("ner", engine, conflict)._with(
            "language", language, "replace"
        )

    def hide(self, *terms: str, conflict: str = "error") -> FluentCleanPrompt:
        """Hide these exact strings wherever they appear."""
        return self._with("hide", tuple(sorted(set(_names(terms, "hide")))), conflict)

    def allow(self, *terms: str, conflict: str = "error") -> FluentCleanPrompt:
        """Never hide these exact strings."""
        return self._with("allow", tuple(sorted(set(_names(terms, "allow")))), conflict)

    def remember(
        self, enabled: bool = True, conflict: str = "error"
    ) -> FluentCleanPrompt:
        """
        Hide a value everywhere once it has been hidden anywhere (default on).

        Notes
        -----
        **User notes.** A patient's name found in the ``name`` column of a CSV
        is then also hidden in the free-text note encoded after it, where no
        field rule could see it. Turn it off only when you need each file's
        output to be independent of what was encoded before.
        """
        return self._with("remember", bool(enabled), conflict)

    def surrogates(self, path: str, conflict: str = "error") -> FluentCleanPrompt:
        """
        Use a custom surrogate set's names (needs ``style('surrogate')``).

        Parameters
        ----------
        path : str
            A ``.yaml``, ``.yml`` or ``.json`` surrogate set.
        conflict : {'error', 'replace'}, default='error'
            What to do if a set was already chosen.

        Returns
        -------
        FluentCleanPrompt
            A new builder. The set is loaded and checked by :meth:`validate`.
        """
        (name,) = _names((path,), "surrogates")
        return self._with("surrogates", name, conflict)

    def pattern_risk(self, mode: str, conflict: str = "error") -> FluentCleanPrompt:
        """
        Choose what a risky custom pattern does: ``warn``, ``ignore`` or ``refuse``.

        Parameters
        ----------
        mode : {'warn', 'ignore', 'refuse'}
            ``warn`` loads the pattern and says what was found and how to fix
            or accept it; ``ignore`` loads it silently; ``refuse`` makes the
            plan invalid until the pattern is rewritten or accepted in its
            pack (``risk: accepted`` with a ``risk_reason``).
        conflict : {'error', 'replace'}, default='error'
            What to do if a mode was already chosen.

        Returns
        -------
        FluentCleanPrompt
            A new builder.

        Raises
        ------
        CleanPromptError
            If ``mode`` is not one of the three.
        """
        if mode not in PATTERN_RISK_MODES:
            msg = f"pattern_risk must be one of {', '.join(PATTERN_RISK_MODES)}, got {mode!r}"
            raise CleanPromptError(msg)
        return self._with("pattern_risk", mode, conflict)

    def action(
        self, kind: str, action: str, conflict: str = "error"
    ) -> FluentCleanPrompt:
        """
        Choose what happens to one kind once detected.

        Parameters
        ----------
        kind : str
            A detection kind, e.g. ``"EMAIL"``.
        action : {'tokenize', 'surrogate', 'report', 'block'}
            See :class:`~scikitplot.cleanprompt._policy.Action`.
        conflict : {'error', 'replace'}, default='error'
            What to do if ``kind`` already has an action.

        Returns
        -------
        FluentCleanPrompt
            A new builder; other kinds keep their actions.

        Raises
        ------
        CleanPromptError
            If the action is unknown or not available for ``kind``, or
            ``kind`` already has one and ``conflict`` is ``'error'``.

        Examples
        --------
        >>> plan = FluentCleanPrompt().action("EMAIL", "surrogate").plan()
        >>> plan.actions
        (('EMAIL', 'surrogate'),)
        """
        if conflict not in ("error", "replace"):
            msg = f"conflict must be 'error' or 'replace', got {conflict!r}"
            raise CleanPromptError(msg)
        current = dict(self._plan.actions)
        if kind in current and conflict == "error":
            msg = (
                f"kind {kind!r} already has action {current[kind]!r}; pass "
                "conflict='replace'"
            )
            raise CleanPromptError(msg)
        try:
            ((_, chosen),) = _normalise_actions([(kind, action)])
        except PolicyError as exc:
            raise CleanPromptError(str(exc)) from None
        current[kind] = chosen.value
        plan = self._plan
        configured = tuple(sorted(set(plan.configured) | {"actions"}))
        return FluentCleanPrompt(
            replace(plan, actions=tuple(sorted(current.items())), configured=configured)
        )

    def pattern_timeout(
        self, seconds: float, conflict: str = "error"
    ) -> FluentCleanPrompt:
        """
        Limit the time each document may spend in the patterns of custom packs.

        Parameters
        ----------
        seconds : float
            The per-document budget. A document that runs past it is not
            cleaned and raises
            :class:`~scikitplot.cleanprompt._exceptions.PatternTimeoutError`.
        conflict : {'error', 'replace'}, default='error'
            What to do if a limit was already chosen.

        Returns
        -------
        FluentCleanPrompt
            A new builder. With custom packs, :meth:`validate` requires the
            ``timeout`` tier (``pip install regex``) and checks that it
            compiles every custom pattern.

        Raises
        ------
        CleanPromptError
            If ``seconds`` is not a positive number.
        """
        try:
            value = check_seconds(seconds)
        except ValueError as exc:
            raise CleanPromptError(str(exc)) from None
        return self._with("pattern_timeout", value, conflict)

    # -- terminal operations ---------------------------------------------

    def plan(self) -> CleanPlan:
        """Return the plan as it stands, without validating it."""
        return self._plan

    def validate(self) -> list[str]:
        """Return every problem with the plan; empty when it can run."""
        return self._plan.validate()

    def build(self) -> CleanPlan:
        """
        Return the plan, or raise listing every problem with it.

        Returns
        -------
        CleanPlan
            Validated.

        Raises
        ------
        CleanPromptError
            With one line per problem.
        """
        problems = self.validate()
        if problems:
            msg = "the plan is not valid:\n" + "\n".join(f"  - {p}" for p in problems)
            raise CleanPromptError(msg)
        return self._plan

    def materialize(self):
        """
        Return a :class:`~scikitplot.cleanprompt._runtime.Cleaner` for this plan.

        Returns
        -------
        Cleaner
            Ready to encode text, files, directories and archives.

        Raises
        ------
        CleanPromptError
            If the plan does not validate, or an entity engine it asks for is
            not usable.
        """
        from ._runtime import Cleaner  # ruff: ignore[import-outside-top-level]

        return Cleaner(self.build())

    def guard(  # noqa: A002 - public keyword
        self,
        format: str = "text",
        verify: bool = True,
    ):
        """
        Return a :class:`~scikitplot.cleanprompt._guard.Guard` for this plan.

        Parameters
        ----------
        format : str, default='text'
            How prompts are read.
        verify : bool, default=True
            Refuse to send when the independent leak check finds a value.

        Returns
        -------
        Guard
            Ready to put in front of any model client.
        """
        from ._guard import Guard  # ruff: ignore[import-outside-top-level]

        return Guard(self.materialize(), format=format, verify=verify)
