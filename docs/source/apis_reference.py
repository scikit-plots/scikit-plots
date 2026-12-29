# ⚠ Caution: Do not edit manually. Regenerate docs/source/apis_reference.py with:
# python -m scikitplot._build_utils.generate_apis_reference rebuild --apply
# Make durable structural/editorial changes in the .py.in template, not the generated docs file.
# API-reference source is maintained from the canonical template:
#
# scikitplot/_build_utils/generate_apis_reference/apis_reference.py.in
#
# pylint: disable=pointless-string-statement
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Configuration for the APIs reference documentation.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap


def _get_guide(
    *refs,
    is_developer=False,
    title=None,
    capitalize=True,
  ):
    """
    Build a readable RST-style reference sentence for the User/Developer guide.

    Parameters
    ----------
    *refs : str
        One or more section reference names usable in :ref:`...` directives.
    is_developer : bool, default=False
        If True, refers to the Developer Guide; otherwise, the User Guide.
    title : str, optional
        Custom title for the guide (overrides automatic User/Developer title).
    capitalize : bool, default=True
        Whether to capitalize the guide title ("User guide" vs "user guide").

    Returns
    -------
    str
        A formatted sentence linking to the specified guide sections.
    """

    # Defensive validation — help catch silent issues
    if not refs:
        raise ValueError("At least one reference name must be provided.")
    if not all(isinstance(r, str) and r.strip() for r in refs):
        raise TypeError("All references must be non-empty strings.")

    # Handle custom or automatic guide name
    guide_name = title or ("Developer" if is_developer else "User")
    if not capitalize:
        guide_name = guide_name.lower()

    # Smart handling of plural/singular language
    num_refs = len(refs)
    if num_refs == 1:
        ref_desc = f":ref:`{refs[0]}` section"
    elif num_refs == 2:
        ref_desc = f":ref:`{refs[0]}` and :ref:`{refs[1]}` sections"
    else:
        # Oxford comma and final conjunction
        joined = ", ".join(f":ref:`{r}`" for r in refs[:-1])
        ref_desc = f"{joined}, and :ref:`{refs[-1]}` sections"

    # Optionally include punctuation and clarity markers
    return f"**{guide_name} guide.** See the {ref_desc} for further details."


def _get_submodule(
    module_name: str,
    submodule_name: str,
    *,
    document_in: str | None = None,
    include_docstring: bool = True,
    strict: bool = True,
    format: str = "rst",
) -> str:
    """
    Dynamically import a submodule and generate its Sphinx documentation directive.

    This is designed for use with Sphinx's autosummary/autodoc extensions,
    ensuring the current module context is properly restored after import.

    Parameters
    ----------
    module_name : str
        Parent module path (e.g. "scikitplot.api").
    submodule_name : str
        Submodule name (e.g. "metrics").
    document_in : str, optional
        The module whose names the section lists. Default: ``module_name``.
        Give the page's own module when it re-exports what a private
        submodule defines (``scikitplot.stats`` and
        ``scikitplot.cexternals._astropy.stats``): readers import, and the
        index links, the public name.
    include_docstring : bool, default=True
        Whether to include the submodule's top-level docstring in the output.
    strict : bool, default=False
        If True, re-raises all exceptions; otherwise, returns a warning comment
        when the submodule fails to import.
    format : {"rst", "markdown"}, default="rst"
        Output format. If "markdown", generates markdown-style references.

    Returns
    -------
    str
        A formatted text block for documentation inclusion.

    Examples
    --------
    >>> # Basic (RST, with docstring)
    >>> print(_get_submodule("scikitplot.api", "metrics"))

    >>> # Markdown, no docstring
    >>> print(_get_submodule("scikitplot.api", "metrics", include_docstring=False, format="markdown"))

    >>> # Graceful failure
    >>> print(_get_submodule("scikitplot.nonexistent", "fake", strict=False))
    """
    full_name = f"{module_name}.{submodule_name}"
    # 1️⃣ Verify the submodule spec exists (exact, no guessing)
    spec = importlib.util.find_spec(full_name)
    if spec is None:
        msg = f"Submodule '{full_name}' not found (not importable)."
        if strict:
            raise ModuleNotFoundError(msg)
        return f".. warning:: {msg}"
    try:
        # 2️⃣ Import only after spec is verified
        # submod = __import__(full_name, fromlist=[""])
        submod = importlib.import_module(full_name)

        # 3️⃣ Verify the module actually corresponds to a real file
        if not spec.origin or spec.origin == "built-in":
            raise ValueError(f"Submodule '{full_name}' has no source file (built-in or namespace).")

        # 4️⃣ Verify docstring existence (exact presence check)
        doc = inspect.getdoc(submod) if include_docstring else None
        doc = textwrap.indent(doc or "No module docstring found.", "   ")
    except ImportError as e:
        if strict:
            raise ImportError(
                f"Failed to import submodule '{submodule_name}' from module '{module_name}'. "
                "Ensure the module is installed and available."
            ) from e
        # Non-strict: surface the failure as a visible warning block instead of
        # silently falling through and emitting an ``.. automodule::`` directive
        # for a module that does not import (which would later fail in Sphinx).
        return (
            f".. warning:: Failed to import submodule `{full_name}` — {type(e).__name__}: {e}"
            if format == "rst"
            else f"> **Warning:** Could not import `{full_name}` ({e})."
        )
    except ValueError as e:
        # Built-in / namespace package with no source file: cannot be autodoc'd.
        if strict:
            raise
        return (
            f".. warning:: Cannot document submodule `{full_name}` — {e}"
            if format == "rst"
            else f"> **Warning:** Cannot document `{full_name}` ({e})."
        )
    # Extract docstring if desired
    # doc = (submod.__doc__ or "").strip() if include_docstring else ""
    # if not doc:
    #     doc = (
    #         "*No module docstring found.*"
    #         if format == "markdown"
    #         else ".. note:: No module docstring found."
    #     )
    # # Choose formatting style
    # if format == "rst":
    #     parts = [
    #         f".. automodule:: {full_name}",
    #         f".. currentmodule:: {module_name}",
    #         # "",
    #         # f"   {doc.replace(chr(10), chr(10) + '   ')}",  # indent docstring for valid RST nesting
    #     ]
    #     return "\n".join(parts)
    # else:  # markdown mode
    #     return f"### `{full_name}`\n\n{doc}\n\n_Current module_: `{module_name}`\n"

    # 5️⃣ Output canonical Sphinx directive (no guessing)
    # .. automodule:: scikitplot.experimental._doremi
    # .. currentmodule:: scikitplot.experimental
    lines = [
        f".. automodule:: {full_name}",
        f".. currentmodule:: {document_in or module_name}\n",
        # f"{doc}\n"
    ]
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# The logic of the API pages. ``conf.py`` hands these functions to the Jinja
# templates ``module.rst.template`` and ``index.rst.template`` with
# :func:`register_api_jinja_globals`; the templates hold no logic of their own.
# Until 2026-12 they did, the two copies disagreed about the module of a
# section, and 47 names of the index led nowhere.
#
# All functions are pure (no I/O, no global state) and deterministic: the same
# input always yields the same output, so re-rendering is a no-op (idempotent).
# ---------------------------------------------------------------------------

import re as _re

# Matches ``.. <directive>:: <target>`` anywhere in an RST block. ``<target>``
# is the first whitespace-delimited token after the directive.
_DIRECTIVE_RE = r"(?m)^\s*\.\.\s+{directive}::\s+(\S+)\s*$"


def slugify_title(title):
    """
    Convert a human section title into a stable RST anchor slug.

    The transformation is identical to the one historically inlined in
    ``module.rst.template`` so that anchors remain backward compatible.

    Parameters
    ----------
    title : str
        The section title, e.g. ``"ModelPlotPy Initializer object"``.

    Returns
    -------
    str
        A lowercase, hyphen-separated slug, e.g.
        ``"modelplotpy-initializer-object"``.

    Examples
    --------
    >>> slugify_title("ModelPlotPy Initializer object")
    'modelplotpy-initializer-object'
    """
    slug = title.lower()
    slug = _re.sub(r"[^a-z0-9 ]+", "-", slug)
    slug = _re.sub(r" +", "-", slug)
    slug = _re.sub(r"^-|-$", "", slug)
    return slug


def unique_anchor(base_anchor, used):
    """
    Return a collision-free anchor and record it in ``used``.

    The first time a ``base_anchor`` is seen it is returned unchanged (so
    existing inbound links keep working); every subsequent occurrence receives
    a deterministic numeric suffix (``-2``, ``-3``, ...). This prevents Sphinx's
    "Duplicate explicit target name" warning when two sections share a title.

    Parameters
    ----------
    base_anchor : str
        The anchor that would be emitted without disambiguation.
    used : list of str
        Mutable accumulator of previously requested ``base_anchor`` values for
        the current page. Updated in place.

    Returns
    -------
    str
        A page-unique anchor.

    Examples
    --------
    >>> seen = []
    >>> unique_anchor("decile_ref-modelplotpy", seen)
    'decile_ref-modelplotpy'
    >>> unique_anchor("decile_ref-modelplotpy", seen)
    'decile_ref-modelplotpy-2'
    """
    seen = used.count(base_anchor)
    used.append(base_anchor)
    return base_anchor if seen == 0 else f"{base_anchor}-{seen + 1}"


def extract_directive_targets(text, directive):
    """
    Extract every target of a given RST directive from a block of text.

    Parameters
    ----------
    text : str or None
        The RST block to scan (typically a section ``"description"``).
    directive : str
        The directive name without the trailing ``::`` (e.g. ``"automodule"``).

    Returns
    -------
    list of str
        Targets in order of appearance. Empty if ``text`` is falsy.

    Examples
    --------
    >>> extract_directive_targets(".. automodule:: a.b\\n.. currentmodule:: a", "automodule")
    ['a.b']
    """
    if not text:
        return []
    return _re.findall(_DIRECTIVE_RE.format(directive=directive), text)


def automoduled_targets(module, sections):
    """
    Collect every module already documented by an explicit ``.. automodule::``.

    This is the set used to suppress redundant autosummary entries whose
    ``:toctree:`` stub would otherwise re-emit ``.. automodule::`` for the same
    object (Sphinx's "duplicate object description" warning).

    Parameters
    ----------
    module : str
        The page-level module (always documented at the top of the page).
    sections : iterable of dict
        The module's ``"sections"`` list; each section's ``"description"`` is
        scanned for embedded ``.. automodule::`` directives.

    Returns
    -------
    set of str
        Fully-qualified module names already documented on the page.
    """
    targets = {module}
    for section in sections:
        targets.update(
            extract_directive_targets(section.get("description"), "automodule")
        )
    return targets


def active_currentmodule(description, default):
    """
    Return the ``currentmodule`` in effect for a section's autosummary entries.

    Parameters
    ----------
    description : str or None
        The section description, possibly containing ``.. currentmodule:: X``.
    default : str
        Fallback when the description declares no ``currentmodule`` (the
        page-level module).

    Returns
    -------
    str
        The last declared ``currentmodule`` target, else ``default``.
    """
    declared = extract_directive_targets(description, "currentmodule")
    return declared[-1] if declared else default


def visible_autosummary(entries, currentmodule, automoduled):
    """
    Drop autosummary entries already documented by an explicit automodule.

    An entry is redundant when its fully-qualified name
    (``currentmodule.entry``) — or the raw entry itself — is in ``automoduled``.
    Removing it loses no information (the object is still documented by its
    ``.. automodule::``) and prevents the duplicate ``:toctree:`` stub.

    Parameters
    ----------
    entries : iterable of str
        The section's ``"autosummary"`` entries (relative to ``currentmodule``).
    currentmodule : str
        The active module context used to qualify each entry.
    automoduled : set of str
        Fully-qualified modules already documented (see
        :func:`automoduled_targets`).

    Returns
    -------
    list of str
        Surviving entries, original order preserved. May be empty, in which case
        the caller must omit the ``.. autosummary::`` block entirely to avoid an
        empty-block warning.

    Examples
    --------
    >>> visible_autosummary(["_annoy", "_annoy.Annoy"],
    ...                     "scikitplot.cexternals",
    ...                     {"scikitplot.cexternals._annoy"})
    ['_annoy.Annoy']
    """
    survivors = []
    for entry in entries or []:
        fqn = f"{currentmodule}.{entry}"
        if fqn in automoduled or entry in automoduled:
            continue
        survivors.append(entry)
    return survivors


def qualified_object(module, obj):
    """
    Build the fully-qualified cross-reference target for the index table.

    Using the fully-qualified name avoids Sphinx's "more than one target found"
    warning for short names that exist in several modules (e.g. ``Annoy``,
    ``get_include``). Render it as ``:obj:`~{qualified_object(...)}``` so the
    ``~`` still abbreviates the displayed label to the last component.

    Parameters
    ----------
    module : str
        The owning module from ``APIS_REFERENCE``.
    obj : str
        The autosummary entry (possibly dotted, relative to ``module``).

    Returns
    -------
    str
        ``"{module}.{obj}"``.

    Examples
    --------
    >>> qualified_object("scikitplot.cexternals", "_annoy.Annoy")
    'scikitplot.cexternals._annoy.Annoy'
    """
    return f"{module}.{obj}"


def register_api_jinja_globals(env, *, importer=None):
    """
    Hand the functions above (and ``imp0rt``) to the API templates.

    ``conf.py`` calls this before it renders them; they need it.

    Parameters
    ----------
    env : jinja2.Environment
        The environment used to render the API templates.
    importer : callable, optional
        Implementation for the ``imp0rt`` global. Defaults to
        :func:`importlib.import_module`.

    Returns
    -------
    jinja2.Environment
        The same ``env``, for chaining.
    """
    env.globals.setdefault("imp0rt", importer or importlib.import_module)
    env.globals.update(
        slugify_title=slugify_title,
        unique_anchor=unique_anchor,
        extract_directive_targets=extract_directive_targets,
        automoduled_targets=automoduled_targets,
        active_currentmodule=active_currentmodule,
        visible_autosummary=visible_autosummary,
        qualified_object=qualified_object,
    )
    return env


"""
CONFIGURING APIS_REFERENCE
==========================

APIS_REFERENCE: dict[str, dict[str, any]]

APIS_REFERENCE maps each module name to a dictionary that consists of the following
components:

short_summary (required)
    The text to be printed on the index page; it has nothing to do the APIs reference
    page of each module.
description (required, `None` if not needed)
    The additional description for the module to be placed under the module
    docstring, before the sections start.
sections (required)
    A list of sections, each of which consists of:
    - title (required, `None` if not needed): the section title, commonly it should
      not be `None` except for the first section of a module,
    - description (optional): the optional additional description for the section,
    - autosummary (required): an autosummary block, assuming current module is the
      current module name.
    - sources (optional): defining-module prefixes used by the maintenance generator
      to place newly exported names in this section without guessing. Calls to
      ``_get_submodule(parent, child)`` in the description are discovered as source
      hints automatically.
    - exclude (optional): public names intentionally omitted from generated coverage
      for this section.

A module entry can also provide optional ``generator`` metadata with:

- ``public_source``: ``"auto"`` (prefer ``__all__``), ``"all"`` (require
  ``__all__``), or ``"local"`` (locally defined public objects only);
- ``ignore``: exported names intentionally not represented in this API page;
- ``sync``: ``False`` to keep the module verify-only.

The canonical maintenance helper is
``scikitplot/_build_utils/generate_apis_reference``. It parses this file with
``ast`` rather than executing it, validates names against an installed/importable
package, and only auto-generates unambiguous symbol-list edits. Editorial titles, descriptions, guide links, ordering, inheritance groupings,
and canonical symbol snapshots live in this ``apis_reference.py.in`` template.
The generated docs file is an output artifact; edit this template, then rebuild it.

Essentially, the rendered page would look like the following:

|---------------------------------------------------------------------------------|
|     {{ module_name }}                                                           |
|     =================                                                           |
|     {{ module_docstring }}                                                      |
|     {{ description }}                                                           |
|                                                                                 |
|     {{ section_title_1 }}   <-------------- Optional if one wants the first     |
|     ---------------------                   section to directly follow          |
|     {{ section_description_1 }}             without a second-level heading.     |
|     {{ section_autosummary_1 }}                                                 |
|                                                                                 |
|     {{ section_title_2 }}                                                       |
|     ---------------------                                                       |
|     {{ section_description_2 }}                                                 |
|     {{ section_autosummary_2 }}                                                 |
|                                                                                 |
|     More sections...                                                            |
|---------------------------------------------------------------------------------|

Hooks will be automatically generated for each module and each section. For a module,
e.g., `scikitplot.api`, the hook would be `feature_extraction_ref`; for a
section, e.g., "From text" under `scikitplot.api`, the hook would be
`feature_extraction_ref-from-text`. However, note that a better way is to refer using
the :mod: directive, e.g., :mod:`scikitplot.api` for the module and
:mod:`scikitplot.api.metrics` for the section. Only in case that a section
is not a particular submodule does the hook become useful, e.g., the "Loaders" section
under `scikitplot.datasets`.
"""

APIS_REFERENCE: dict[str, dict[str, any]] = {
    "scikitplot": {
        "short_summary": "Settings and information visualization tools.",
        # "description": None,
        "sections": [
            {
                "title": (
                    "Version Tracking"
                ),
                # "description": None,
                "autosummary": [
                    # "__git_hash__",
                    "__version__",
                    "__version_iso_8601__",
                    "online_help",
                ],
                # for inheritance-diagram
                "classes": [],
            },
            {
                "title": (
                    "Configure global settings and get information about the working environment."
                ),
                # "description": None,
                "autosummary": [
                    "config_context",
                    "get_config",
                    "set_config",
                    "show_config",
                    "show_runtime",
                    "show_versions",
                ],
            },
            {
                "title": (
                    "Module-Level Globals"
                ),
                # "description": None,
                "autosummary": [
                    "get_logger",
                    "logger",
                ],
            },
        ],
    },
    "scikitplot.agent": {
        "short_summary": "Bounded, audited tool use: a planner proposes, the runtime disposes.",
        "description": _get_guide("agent-index"),
        "sections": [
            {
                "title": "Agent loop",
                "autosummary": [
                    "Agent",
                    "Decision",
                    "Action",
                    "Usage",
                ],
            },
            {
                "title": "Sub-runs and evaluation",
                "autosummary": [
                    "delegate",
                    "DelegateTool",
                    "evaluate_audit",
                    "AuditEvaluation",
                    "RunSummary",
                ],
            },
            {
                "title": "Workflow graphs",
                "autosummary": [
                    "WorkflowGraph",
                    "Task",
                    "FanOut",
                    "Branch",
                    "Finish",
                    "Edge",
                    "WorkflowView",
                    "StepSummary",
                    "REDUCERS",
                    "WorkflowError",
                    "WorkflowBranchError",
                ],
            },
            {
                "title": "Artifacts",
                "autosummary": [
                    "ArtifactStore",
                    "MemoryArtifactStore",
                    "DirectoryArtifactStore",
                ],
            },
            {
                "title": "Long-term memory",
                "autosummary": [
                    "LongTermRecord",
                    "LongTermMemory",
                    "FileLongTermMemory",
                ],
            },
            {
                "title": "Plans",
                "autosummary": [
                    "PlanItem",
                    "PlanStatus",
                    "MAX_PLAN_ITEMS",
                    "check_plan_change",
                ],
            },
            {
                "title": "Tools, policy and limits",
                "autosummary": [
                    "Tool",
                    "ToolEffect",
                    "Toolset",
                    "Policy",
                    "Limits",
                    "GateKind",
                    "GateResult",
                ],
            },
            {
                "title": "Run state and approval",
                "autosummary": [
                    "RunState",
                    "RunStatus",
                    "StopReason",
                    "Step",
                    "StepOutcome",
                    "Spent",
                    "ApprovalRequest",
                    "Approval",
                    "StateStore",
                    "MemoryStore",
                    "JsonFileStore",
                ],
            },
            {
                "title": "Audit trail",
                "autosummary": [
                    "AuditSink",
                    "MemoryAuditSink",
                    "JsonlAuditSink",
                    "read_audit",
                    "verify_audit",
                ],
            },
            {
                "title": "Errors",
                "autosummary": [
                    "AgentError",
                    "ErrorCode",
                    "SchemaError",
                    "StateError",
                ],
            },
            {
                "title": "Schemas and canonical values",
                "autosummary": [
                    "check_schema",
                    "validate",
                    "canonical_json",
                    "digest",
                    "plain",
                ],
            },
        ],
    },
    "scikitplot.annoy": {
        "short_summary": "ANNoy (Approximate Nearest Neighbors Oh Yeah)",
        "description": _get_guide("annoy-index"),
        "sections": [
            {
                "title": "ANNoy (:mod:`cython` based ``scikitplot/annoy/_annoy``)",
                "description": "ANNoy (Approximate Nearest Neighbors Oh Yeah)",
                "autosummary": [
                    "_annoy.Index",
                ],
                # for inheritance-diagram
                "classes": [
                    "_annoy.Index",
                ],
            },
            {
                "title": "ANNoy (cpp based ``scikitplot/cexternals/_annoy``)",
                "description": "ANNoy (Approximate Nearest Neighbors Oh Yeah)",
                "autosummary": [
                    # "get_include",
                    "Annoy",
                    "AnnoyIndex",
                    "Index",
                    "threads_info",
                ],
                # for inheritance-diagram
                "classes": [
                    "Index",
                ],
            },
            {
                "title": "ANNoy (cpp based :py:class:`~.scikitplot.annoy.Index` Mixins)",
                "description": None,
                "autosummary": [
                    "CompressMode",
                    "IndexIOMixin",
                    "MetaMixin",
                    "NDArrayMixin",
                    "PickleMixin",
                    "PickleMode",
                    "PlottingMixin",
                    "VectorOpsMixin",
                ],
            },
        ],
    },
    "scikitplot.api": {
        "short_summary": "Functional Api for Visualizations (function-based, implicit)",
        "description": _get_guide("api-index"),
        "sections": [
            {
                "title": "Plot a PCA representation",
                "description": (
                    _get_submodule("scikitplot.api", "decomposition")
                    + "\n\n" +
                    _get_guide("decomposition-index")
                ),
                "autosummary": [
                    "decomposition.plot_embedding_projection",
                    "decomposition.plot_pca_2d_projection",
                    "decomposition.plot_pca_component_variance",
                    "decomposition.project_embeddings",
                ],
            },
            {
                "title": "Plot Estimators (model) object instances",
                "description": (
                    _get_submodule("scikitplot.api", "estimators")
                    + "\n\n" +
                    _get_guide("estimators-index")
                ),
                "autosummary": [
                    # Regressor estimators
                    # Classifier estimators
                    "estimators.plot_feature_importances",
                    # Classifier models scalability
                    "estimators.plot_learning_curve",
                    # Cluster estimators
                    "estimators.plot_elbow",
                ],
            },
            {
                "title": "Plot model evaluation metrics",
                "description": (
                    _get_submodule("scikitplot.api", "metrics")
                    + "\n\n" +
                    _get_guide("metrics-index")
                ),
                "autosummary": [
                    # Regression metrics
                    "metrics.plot_residuals_distribution",
                    # Classification metrics
                    "metrics.plot_classifier_eval",
                    "metrics.plot_confusion_matrix",
                    "metrics.plot_precision_recall",
                    "metrics.plot_roc",
                    # Classification models scalability
                    "metrics.plot_calibration",
                    # Clustering metrics
                    "metrics.plot_silhouette",
                    # Retrieval metrics
                    "metrics.plot_retrieval_at_k",
                    "metrics.plot_retrieval_difference",
                    # Comparison of models
                    "metrics.plot_critical_difference",
                ],
            },
            {
                "title": "API Development Utilities",
                "description": (
                    _get_guide("developers-guide-index", is_developer=True)
                    # _get_submodule("scikitplot.api", "utils")
                    # + "\n\n" +
                    # _get_guide("utils-index")
                ),
                "autosummary": [
                    # _helper
                    "_utils.validate_labels",
                    "_utils.cumulative_gain_curve",
                    "_utils.binary_ks_curve",
                    # validation
                    "_utils.validate_plotting_kwargs",
                ],
            },
            {
                "title": "Figure Utilities",
                "autosummary": [
                    "stack",
                ],
            },
        ],
        # Subpackages (their members are documented above), the deprecated
        # ``plotters`` shim and the pytest runner are not API objects.
        "generator": {
            "ignore": ["decomposition", "estimators", "metrics", "plotters", "test"],
        },
    },
    "scikitplot.cexperimental": {
        "short_summary": "C-Experimental Python modules based on C/CPP.",
        "description": _get_guide("cexperimental-index"),
        "sections": [
            {
                "title": "Cython Bindings samples",
                "description": (
                    _get_submodule("scikitplot.cexperimental", "_cy_cexperimental")
                    + "\n\n" +
                    _get_guide("cexperimental-index")
                ),
                "autosummary": [
                    # "_cy_cexperimental",
                    "_cy_cexperimental.expit",
                    "_cy_cexperimental.log_expit",
                    "_cy_cexperimental.logit",
                ],
            },
            {
                "title": "Pybind11 Bindings samples",
                "description": (
                    _get_submodule("scikitplot.cexperimental", "_py_cexperimental")
                    + "\n\n" +
                    _get_guide("cexperimental-index")
                ),
                "autosummary": [
                    # "_py_cexperimental",
                    "_py_cexperimental.py_print",
                ],
            },
            {
                "title": "Python samples",
                "description": (
                    _get_submodule("scikitplot.cexperimental", "_logsumexp")
                    + "\n\n" +
                    _get_guide("cexperimental-index")
                ),
                "autosummary": [
                    # "_logsumexp",
                    "_logsumexp.sigmoid",
                    "_logsumexp.softmax",
                    "_logsumexp.logsumexp",
                    "_logsumexp.log_softmax",
                ],
            },
        ],
    },
    "scikitplot.cexternals": {
        "short_summary": "C-Externals Python modules based on C/CPP.",
        "description": _get_guide("cexternals-index"),
        "sections": [
            {
                "title": "Spotify ANNoy as submodule.",
                "description": (
                    _get_submodule("scikitplot.cexternals", "_annoy")
                    + "\n\n" +
                    _get_guide("cexternals-annoy-index")
                ),
                "autosummary": [
                    "_annoy",
                    "_annoy.annoylib",
                    "_annoy.Annoy",
                    "_annoy.AnnoyIndex",
                ],
                # for inheritance-diagram
                "classes": [
                    "_annoy.Annoy",
                    "_annoy.AnnoyIndex",
                ],
            },
            {
                "title": "astropy stats as submodule.",
                "description": (
                    _get_submodule("scikitplot.cexternals", "_astropy")
                    + "\n\n" +
                    _get_guide("cexternals-astropy-index")
                ),
                "autosummary": [
                    "_astropy",
                    "_astropy.stats",
                ],
            },
            {
                "title": "NumPy f2py as submodule.",
                "description": (
                    _get_submodule("scikitplot.cexternals", "_f2py")
                    + "\n\n" +
                    _get_guide("cexternals-f2py-index")
                ),
                "autosummary": [
                    "_f2py",
                    "_f2py.get_include",
                ],
            },
            {
                "title": "NumCpp header's as submodule.",
                "description": (
                    _get_submodule("scikitplot.cexternals", "_numcpp")
                    + "\n\n" +
                    _get_guide("cexternals-numcpp-index")
                ),
                "autosummary": [
                    "_numcpp",
                ],
            },
        ],
    },
    "scikitplot.cleanprompt": {
        "short_summary": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
        # "description": None,
        "description": _get_guide("cleanprompt-index"),
        "sections": [
            {
                "title": "API Encode Prompt",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "EncodedPrompt",
                    "Handle",
                    "Session",
                    "decode",
                    "encode",
                    "session",
                ],
            },
            {
                "title": "APP Session Store",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "SessionStore",
                    "create_app",
                ],
            },
            # {
            #     "title": "Artifact Plan",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "PATH_PATTERN",
            #         # "ArtifactPlan",
            #         # "encode_artifact",
            #         # "path_seed",
            #         # "plan_artifact",
            #     ],
            # },
            # {
            #     "title": "Bridge any Model you Run as a Command",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "run_command",
            #         # "split_command",
            #     ],
            # },
            # {
            #     "title": "Canonical",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "canonical",
            #         # "normal_form",
            #         # "value_pattern",
            #     ],
            # },
            {
                "title": "Capability",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "TIERS",
                    "CapabilityReport",
                    "CapabilityStatus",
                    "capabilities",
                    "probe",
                    "require",
                ],
            },
            # {
            #     "title": "Catalog Artifact",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "AT_REST_PACKS",
            #         # "COMPILED_PATH",
            #         # "CONFIG_DIR",
            #         # "Catalog",
            #         # "at_rest_findings",
            #         # "builtin_catalog",
            #         # "check_compiled",
            #         # "compile_config",
            #         # "write_compiled",
            #     ],
            # },
            # {
            #     "title": "Code Discovery",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "COLUMN_KEYWORDS",
            #         # "COLUMN_METHODS",
            #         # "Discovery",
            #         # "discover",
            #     ],
            # },
            # {
            #     "title": "Corpus Bridge",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "DERIVED_FIELDS",
            #         # "TEXT_FIELDS",
            #         # "read_text",
            #         # "redact_documents",
            #         # "register_corpus_readers",
            #     ],
            # },
            {
                "title": "Custom Domain and Point",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    # "MAX_FILE_BYTES",
                    "load_custom",
                    "with_custom",
                ],
            },
            {
                "title": "Detector Registry",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "Detector",
                    "DetectorRegistry",
                    "LiteralDetector",
                    "RegexDetector",
                    "default_registry",
                ],
            },
            {
                "title": "Diagnosis",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "BlindSpot",
                    "Diagnosis",
                    "Suggestion",
                    "describe_outcome",
                    "diagnose",
                    "suggest_terms",
                    # _diagnostics: what each engine detects, per entity
                    "CoverageRow",
                    "coverage_matrix",
                ],
            },
            # {
            #     "title": "Document Regions",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "FORMATS",
            #         # "ROLES",
            #         # "Region",
            #         # "detect_format",
            #         # "regions_for",
            #     ],
            # },
            {
                "title": "Redactor",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "Redactor",
                    "reserved_label_spans",
                    "resolve_spans",
                    "restore",
                ],
            },
            {
                "title": "Engines Named-entity",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "CANONICAL_LABELS",
                    "DEFAULT_ENGINE",
                    "ENGINES",
                    "ENGINE_MODES",
                    "EngineSpec",
                    "build_detectors",
                    "canonical_label",
                    "describe_engines",
                    "resolve_engine",
                    "trim_entity_span",
                    # readiness of an engine before use
                    "EngineReadiness",
                    "engine_readiness",
                ],
            },
            # {
            #     "title": "File Spec",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "LOCK_TIMEOUT",
            #         # "atomic_write",
            #         # "locked",
            #     ],
            # },
            {
                "title": "Format Spec",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "FormatSpec",
                    # "format_from_document",
                ],
            },
            {
                "title": "Guard Spec",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "Guard",
                    "StreamDecoder",
                ],
            },
            {
                "title": "Language Spec",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "DEFAULT_LANGUAGE",
                    "LANGUAGES",
                    "MODEL_SIZES",
                    "MULTILINGUAL_MODEL",
                    "LanguageSpec",
                    "installed_models",
                    "resolve_model",
                    "supported_languages",
                ],
            },
            {
                "title": "Mcp Server",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    # "PROTOCOL_VERSIONS",
                    "McpServer",
                    # "serve",
                ],
            },
            {
                "title": "Ner Detector",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "DEFAULT_ENTITY_LABELS",
                    "DEFAULT_MODEL",
                    "NerDetector",
                    "spacy_detector",
                ],
            },
            {
                "title": "Nltk Detector",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    # "REQUIRED_CORPORA",
                    "NltkDetector",
                    "nltk_detector",
                    "corpora_status",
                ],
            },
            # {
            #     "title": "Office Limits",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "OFFICE_EXTENSIONS",
            #         # "OfficeLimits",
            #         # "extract_office_text",
            #     ],
            # },
            {
                "title": "Pack Pattern Detector",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    # "VALUE_GROUP",
                    # "CodeSpec",
                    "FieldSpec",
                    "PackError",
                    # "PackPatternDetector",
                    "PackSpec",
                    # "normalise_field",
                    # "pack_detectors",
                    # "pack_from_document",
                ],
            },
            {
                "title": "Pattern Spec",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "PATTERNS",
                    "PatternSpec",
                    "default_patterns",
                    "get_pattern",
                    "luhn_ok",
                    # _pattern_risk: catastrophic-backtracking analysis of a pattern
                    "PatternRiskWarning",
                    "analyse_pattern",
                ],
            },
            {
                "title": "Plan Spec",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    # "KEEPABLE",
                    # "PLAN_SCHEMA",
                    "CleanPlan",
                    "FluentCleanPrompt",
                    # "load_plan",
                    # "plan_from_dict",
                    # "save_plan",
                ],
            },
            {
                "title": "Policy Spec",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "DEFAULT_LIMITS",
                    "DEFAULT_POLICY",
                    "DEFAULT_TAG_STYLE",
                    "ACTIONS",
                    "Action",
                    "Limits",
                    "OverlapStrategy",
                    "RedactionPolicy",
                    "TagStyle",
                ],
            },
            {
                "title": "Render Helper",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "ANSI",
                    "highlight_placeholders",
                    "restoration_note",
                    "should_colorize",
                    "summary_table",
                ],
            },
            {
                "title": "Runtime Helper",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    # "SKIPPED_DIRECTORIES",
                    "Cleaner",
                    "Encoded",
                    "Item",
                    # "kind_totals",
                    # "restore_archive",
                    # "restore_tree",
                    # "sentinel",
                ],
            },
            # {
            #     "title": "Schema Helper",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "NEUTRAL_ROLE",
            #         # "ROLES",
            #         # "SCHEMA_KINDS",
            #         # "infer_role",
            #         # "is_safe_to_rename",
            #         # "path_surrogate",
            #         # "role_for",
            #         # "schema_surrogate",
            #     ],
            # },
            # {
            #     "title": "Serve (flask) Web Interface",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "container_files",
            #         # "resolve_bind",
            #         # "serve",
            #     ],
            # },
            # {
            #     "title": "Session Interactive Terminal",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "run_session",
            #     ],
            # },
            # {
            #     "title": "Structured Text",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "SPLITTERS",
            #         # "FieldDetector",
            #         # "FieldRegion",
            #         # "field_regions",
            #         # "json_tokens",
            #         # "match_field",
            #         # "record_starts",
            #     ],
            # },
            # {
            #     "title": "Surrogate Text",
            #     # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
            #     "autosummary": [
            #         # "DEFAULT_STYLE",
            #         # "STYLES",
            #         # "SURROGATE_KINDS",
            #         # "surrogate_for",
            #     ],
            # },
            {
                "title": "Vault",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    "Vault",
                ],
            },
            {
                "title": "Vault Encryption",
                # "description": "Anonymize sensitive information in text prompts before sending them to LLM applications.",
                "autosummary": [
                    # "CIPHERS",
                    # "DEFAULT_CIPHER",
                    # "PORTABLE_CIPHER",
                    "decrypt_mapping",
                    "encrypt_mapping",
                    "new_key",
                    # "new_passphrase",
                    # "resolve_cipher",
                ],
            },
            {
                "title": "Results and Types",
                "autosummary": [
                    "Entry",
                    "RedactionResult",
                    "RestorationResult",
                    "Span",
                    "Stats",
                    "as_dict",
                ],
            },
            {
                "title": "Errors and Warnings",
                "autosummary": [
                    "CleanPromptError",
                    "BlockedError",
                    "CapabilityError",
                    "DetectorError",
                    "LeakError",
                    "LimitExceededError",
                    "OverlapError",
                    "PatternError",
                    "PatternTimeoutError",
                    "PolicyError",
                    "RestorationError",
                ],
                # for inheritance-diagram
                "classes": [
                    "CleanPromptError",
                ],
            },
            {
                "title": "Logging and Audit",
                "autosummary": [
                    "AUDIT_LOGGER_NAME",
                    "LOGGER_NAME",
                    "JsonFormatter",
                    "SecretFilter",
                    "VaultScrubber",
                    "audit",
                    "configure_logging",
                    "get_logger",
                    "log_level_from_env",
                    "redacting",
                ],
            },
            {
                "title": "Pattern Catalog and Surrogate Sets",
                "autosummary": [
                    "Catalog",
                    "builtin_catalog",
                    "SurrogateSet",
                    "load_surrogate_set",
                ],
            },
            {
                "title": "Corpus Integration",
                "autosummary": [
                    "redact_documents",
                    "register_corpus_readers",
                ],
            },
        ],
        # The distribution version is metadata, not an API object.
        "generator": {"ignore": ["__version__"]},
    },
    "scikitplot.config": {
        "short_summary": "config.",
        "description": None,
        "sections": [
            {
                "title": "Research and Citation Resources",
                "description": "Cite your source automatically (e.g., .bib, .cff, APA, MLA, IEEE, AMA, Chicago, and Harvard)",
                "autosummary": [
                    "__bibtex__",
                    "__citation__",
                    "citation",
                ],
            },
            {
                "title": "Global Configuration",
                "description": "Read, change and temporarily override package settings.",
                "autosummary": [
                    "config_context",
                    "get_config",
                    "set_config",
                    "show_config",
                ],
            },
        ],
        # The pytest runner is tooling, not an API object.
        "generator": {"ignore": ["test"]},
    },
    "scikitplot.corpus": {
        "short_summary": "Document corpus ingestion, chunking, filtering, embedding, and export pipeline for NLP and ML workflows.",
        "description": _get_guide("corpus-index"),
        "sections": [
            {
                "title": "Adapter layer",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # LLM consumer adapters
                    "to_langchain_documents",
                    "to_langgraph_state",
                    "to_mcp_resources",
                    "to_mcp_tool_result",
                    "to_huggingface_dataset",
                    "to_rag_tuples",
                    "to_jsonl",
                    # ML / tensor adapters (new)
                    "to_numpy_arrays",
                    "to_tensorflow_dataset",
                    "to_torch_dataloader",
                    # Retriever / server adapters
                    "LangChainCorpusRetriever",
                    "MCPCorpusServer",
                ],
                # for inheritance-diagram
                "classes": [
                    "LangChainCorpusRetriever",
                    "MCPCorpusServer",
                ],
            },
            {
                "title": "Agentic Retrieval Session",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "AgenticRetrievalSession",
                    "BudgetPolicy",
                    "InvestigationOutcome",
                    "InvestigationStatus",
                    "RoutePlan",
                    "StopReason",
                    "SufficiencySignals",
                    "route",
                    "run_investigation",
                    "RoutingPolicy",
                    "RoutingRule",
                    "QueryShape",
                    "DEFAULT_ROUTING_POLICY",
                    "query_tokens",
                ],
            },
            {
                "title": "Archive within Archive Handler",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "extract_archive",
                    "is_archive",
                ],
            },
            {
                "title": "Artifact Handler",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "ANNIndexArtifact",
                    "ArtifactError",
                ],
            },
            # {
            #     "title": "Atomic File Handler",
            #     # "description": (
            #     #     _get_submodule("scikitplot.corpus", "__init__")
            #     # ),
            #     "autosummary": [
            #         # "atomic_write_bytes",
            #         # "atomic_write_path",
            #     ],
            # },
            {
                "title": "Base Classes",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "ChunkerBase",
                    # Concrete built-in filters
                    "CodeAwareFilter",
                    "DefaultFilter",
                    "NonBlankFilter",
                    # Abstract bases
                    "DocumentReader",
                    # Utility readers
                    "DummyReader",
                    "FilterBase",
                    # Pipeline resilience
                    "PipelineGuard",
                    # What a read covered
                    "ReadCoverage",
                ],
                # for inheritance-diagram
                "classes": [
                    "DocumentReader",
                    "DummyReader",
                ],
            },
            # {
            #     "title": "Canonical Encoding",
            #     # "description": (
            #     #     _get_submodule("scikitplot.corpus", "__init__")
            #     # ),
            #     "autosummary": [
            #         # "CANONICAL_VERSION",
            #         # "CanonicalError",
            #         # "canonical_bytes",
            #         # "canonical_digest",
            #     ],
            #     # for inheritance-diagram
            #     "classes": [],
            # },
            {
                "title": "Capability Status",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "CapabilityStatus",
                    "capability_snapshot",
                    "distribution_version",
                    "probe_backend",
                    # _capabilities: what a component needs, and whether it is there
                    "CapabilityRegistry",
                    "CapabilityReport",
                    "CapabilitySpec",
                    "capability_report",
                    "component_capabilities",
                    "default_capability_registry",
                ],
                # for inheritance-diagram
                "classes": [],
            },
            {
                "title": "Component Spec",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "ComponentCatalog",
                    "ComponentSpec",
                    "DiscoveryOutcome",
                    "DiscoveryStatus",
                    "component_catalog",
                ],
                # for inheritance-diagram
                "classes": [],
            },
            # {
            #     "title": "Collection Membership",
            #     # "description": (
            #     #     _get_submodule("scikitplot.corpus", "__init__")
            #     # ),
            #     "autosummary": [
            #         # "CollectionError",
            #         # "CorpusCollection",
            #         # "Member",
            #     ],
            #     # for inheritance-diagram
            #     "classes": [],
            # },
            {
                "title": "Chunkers",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _chunker_bridge
                    "ChunkedTextList",
                    "ChunkerBridge",
                    "FixedWindowChunkerBridge",
                    "ParagraphChunkerBridge",
                    "ProtocolChunkerBridge",
                    "SemanticChunkerBridge",
                    "SentenceChunkerBridge",
                    "WordChunkerBridge",
                    "bridge_chunker",
                    "register_bridge",
                    "unregister_bridge",
                    # _custom_tokenizer
                    # Protocols
                    "TokenizerProtocol",
                    "SentenceSplitterProtocol",
                    "StemmerProtocol",
                    "LemmatizerProtocol",
                    # Callable wrappers
                    "FunctionTokenizer",
                    "FunctionSentenceSplitter",
                    "FunctionStemmer",
                    "FunctionLemmatizer",
                    # Registry
                    "CustomTokenizerRegistry",
                    "register_tokenizer",
                    "get_tokenizer",
                    "register_sentence_splitter",
                    "get_sentence_splitter",
                    "register_stemmer",
                    "get_stemmer",
                    "register_lemmatizer",
                    "get_lemmatizer",
                    # Script detection
                    "ScriptType",
                    "detect_script",
                    "is_cjk_char",
                    "is_rtl_char",
                    "split_cjk_chars",
                    "MULTI_SCRIPT_SENTENCE_RE_PATTERN",
                    # Layer 1 — Script segmentation
                    "ScriptSpan",
                    "ScriptSegmenter",
                    # _fixed_window
                    "FixedWindowChunker",
                    "FixedWindowChunkerConfig",
                    "WindowUnit",
                    # _language_data
                    # Core lookup tables
                    "ISO_TO_NLTK",
                    "ISO_TO_NAME",
                    "NLTK_TO_ISO",
                    "NLTK_STOPWORD_LANGUAGES",
                    "BUILTIN_LANG_STOPWORDS",
                    # Helpers
                    "coerce_language",
                    "resolve_stopwords",
                    "iso_to_nltk",
                    "nltk_to_iso",
                    # _multilang_mixin
                    "MultilangConfig",
                    "MultilangMixin",
                    # _paragraph
                    "ParagraphChunker",
                    "ParagraphChunkerConfig",
                    # _recursive
                    "ParentChildChunker",
                    "ParentChildChunkerConfig",
                    "RecursiveChunker",
                    "RecursiveChunkerConfig",
                    # _semantic
                    "SemanticBackend",
                    "SemanticChunker",
                    "SemanticChunkerConfig",
                    # _sentence
                    "SentenceBackend",
                    "SentenceChunker",
                    "SentenceChunkerConfig",
                    # _structure
                    "StructureChunker",
                    "StructureChunkerConfig",
                    # _word
                    "LemmatizationBackend",
                    "StemmingBackend",
                    "StopwordSource",
                    "TokenizerBackend",
                    "WordChunker",
                    "WordChunkerConfig",
                    # _writing_system
                    # Built-in strategies (also useful standalone)
                    "ArabicMorphologicalStrategy",
                    "CJKCharacterStrategy",
                    "DeterminativeGroupStrategy",
                    "DictionaryBoundaryStrategy",
                    "EthiopicStrategy",
                    "GraphemeClusterStrategy",
                    "IndicAksharaStrategy",
                    "JapaneseStrategy",
                    "KoreanSyllableStrategy",
                    "MongolianStrategy",
                    # Protocol
                    "SegmentationStrategy",
                    "SpacePunctuationStrategy",
                    "TibetanStrategy",
                    # Adapter (Layer 2 public entry point)
                    "WritingSystemAdapter",
                    # Config
                    "WritingSystemAdapterConfig",
                ],
            },
            {
                "title": "Corpus Builder",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "BuildResult",
                    "BuilderConfig",
                    "CorpusBuilder",
                    "ReuseReport",
                ],
                # for inheritance-diagram
                "classes": [
                    "CorpusBuilder",
                ],
            },
            {
                "title": "Custom Hooks",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # Layer 7 — Builder factories
                    "BuilderFactories",
                    # Layer 2 — Chunkers
                    "CustomChunker",
                    # Layer 5 — NLP Enricher
                    "CustomEnricherConfig",
                    # Layer 3 — Filters
                    "CustomFilter",
                    "CustomNLPEnricher",
                    # Layer 4 — Normalizers
                    "CustomNormalizer",
                    # Layer 8 — Similarity scorer
                    "CustomRetrievalIndex",
                    "FactoryCorpusBuilder",
                    # Layer 6 — Pipeline hooks
                    "HookableCorpusPipeline",
                    "PipelineHooks",
                ],
            },
            {
                "title": "Diagnostic Error Record",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "ErrorCategory",
                    "ErrorRecord",
                ],
                # for inheritance-diagram
                "classes": [],
            },
            {
                "title": "Downloader",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "AnyDownloader",
                    "BaseDownloader",
                    "CustomDownloader",
                    "DownloadResult",
                    "GitHubDownloader",
                    "GoogleDriveDownloader",
                    "WebDownloader",
                    "YouTubeDownloader",
                    # _downloader._policy, and the plan of one download
                    "DownloadPlan",
                    "DownloadPolicy",
                    "download_policy",
                ],
                # for inheritance-diagram
                "classes": [
                    "BaseDownloader",
                    "AnyDownloader",
                ],
            },
            {
                "title": "Embeddings",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _cache_policy
                    "CachePolicy",
                    "CacheStatus",
                    "CachedEmbeddings",
                    "resolve_hub_revision",
                    # _embedding
                    "DEFAULT_CACHE_DIR",
                    "DEFAULT_MODEL",
                    "EmbeddingEngine",
                    # _hashing
                    "HashEmbedder",
                    # _multimodal_embedding
                    "DEFAULT_AUDIO_MODEL",
                    "DEFAULT_IMAGE_MODEL",
                    "DEFAULT_TEXT_MODEL",
                    "LLMTrainingExporter",
                    "MultimodalEmbeddingEngine",
                ],
            },
            {
                "title": "Embedding Manifest",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "EmbeddingManifest",
                    "IncompatibleEmbeddingsError",
                ],
            },
            {
                "title": "Enricher",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _nlp_enricher
                    "BUILTIN_STOPWORDS",
                    "EnricherConfig",
                    "NLPEnricher",
                    # _simple
                    "SimpleEnricherSpec",
                    "SimpleFrequencyEnricher",
                ],
            },
            {
                "title": "Evaluation: Retrieval and Answer Metrics, Scorers",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _metrics._ranking
                    "hit_rate_at_k",
                    "mean_average_precision",
                    "mean_reciprocal_rank",
                    "ndcg_at_k",
                    "precision_at_k",
                    "r_precision",
                    "ranking_metrics",
                    "recall_at_k",
                    # _metrics._calibration
                    "binary_log_loss",
                    "brier_score",
                    "calibration_report",
                    "expected_calibration_error",
                    "reliability_table",
                    "CALIBRATION_STRATEGIES",
                    # _metrics._text
                    "anls_score",
                    "edit_similarity",
                    "edit_similarity_score",
                    "exact_match_score",
                    "normalize_answer",
                    "token_f1_score",
                    # _metrics._scorer (scikit-learn compatible)
                    "ScorerBackendInfo",
                    "get_corpus_scorer",
                    "get_corpus_scorer_names",
                    "make_corpus_scorer",
                    "scorer_backend_info",
                    # _metrics._evaluate (harness and reports)
                    "EvaluationComparison",
                    "MetricComparison",
                    "QueryEvaluation",
                    "RetrievalEvaluation",
                    "evaluate_retrieval",
                    # _metrics._inputs
                    "UndefinedMetricWarning",
                    "ranked_ids",
                ],
                # for inheritance-diagram
                "classes": [
                    "EvaluationComparison",
                    "MetricComparison",
                    "QueryEvaluation",
                    "RetrievalEvaluation",
                    "ScorerBackendInfo",
                ],
            },
            {
                "title": "Evaluation: LLM Judges, Answer Harness, Agreement",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _metrics._llm (provider adapters)
                    "CacheError",
                    "Completion",
                    "IncompleteCompletionError",
                    "LLM",
                    "make_llm",
                    # _metrics._judge
                    "JudgeParseError",
                    "JudgeResult",
                    "LLMJudge",
                    "context_texts",
                    "parse_verdict",
                    # _metrics._answers (harness and reports)
                    "AnswerEvaluation",
                    "AnswerItem",
                    "PreferenceEvaluation",
                    "evaluate_answers",
                    "evaluate_preference",
                    # _metrics._agreement
                    "cohen_kappa",
                    "fleiss_kappa",
                    "krippendorff_alpha",
                ],
                # for inheritance-diagram
                "classes": [
                    "AnswerEvaluation",
                    "AnswerItem",
                    "Completion",
                    "JudgeResult",
                    "LLM",
                    "LLMJudge",
                    "PreferenceEvaluation",
                ],
            },
            {
                "title": "Export",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _export
                    "export_documents",
                    "load_documents",
                ],
            },
            {
                "title": "Filter (backend-neutral) Expressions",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "And",
                    "Eq",
                    "Exists",
                    "Filter",
                    "FilterCapability",
                    "In",
                    "Not",
                    "NotEq",
                    "NotIn",
                    "Or",
                    "Range",
                    "SecurityFilter",
                    "UnsupportedOperatorError",
                    "filter_from_dict",
                    "filter_to_dict",
                    "filterable_fields",
                    "validate_filter",
                ],
            },
            {
                "title": "Generator Index",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "IndexGeneration",
                    "derive_generation",
                ],
            },
            {
                "title": "Document Identity",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "DocIdScheme",
                    "IDENTITY_HEX_WIDTH",
                    "IncompatibleSchemaError",
                    "UUID7Generator",
                    "assign_doc_ids",
                    "doc_id_scheme_of",
                    "uuid7",
                    "uuid7_unix_ms",
                ],
            },
            {
                "title": "Graph Node",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "EdgeTrust",
                    "GraphEdge",
                    "GraphNode",
                    "GraphQuery",
                    "GraphResponse",
                    "NodeKind",
                    "RelationType",
                    "derive_graph",
                ],
            },
            {
                "title": "Hierarchy Report",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "HierarchyReport",
                    "Section",
                    "ancestors",
                    "children",
                    "derive_sections",
                    "descendants",
                    "validate_hierarchy",
                ],
            },
            {
                "title": "Metadata",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _metadata
                    "CollectionManifest",
                    "CorpusStats",
                    "compute_stats",
                    "provenance_from_filename",
                ],
            },
            {
                "title": "Normalizers",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _normalizer
                    "DedupLinesNormalizer",
                    "GraphemeClusterNormalizer",
                    "HTMLStripNormalizer",
                    "LanguageDetectionNormalizer",
                    "LowercaseNormalizer",
                    "NormalizationPipeline",
                    "NormalizerBase",
                    "UnicodeNormalizer",
                    "WhitespaceNormalizer",
                    # _text_normalizer
                    "TextNormalizer",
                    "TextNormalizerConfig",
                    "normalize_text",
                ],
            },
            {
                "title": "Pipeline",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "CorpusPipeline",
                    "PipelineResult",
                    "create_corpus",
                ],
                # for inheritance-diagram
                "classes": [
                    "CorpusPipeline",
                    "PipelineResult",
                ],
            },
            {
                "title": "Plan Fluent Facade",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "CONFIG_DOMAINS",
                    "ConfigConflictError",
                    "CorpusPlan",
                    "FluentCorpus",
                ],
                # for inheritance-diagram
                "classes": [
                    "CorpusPlan",
                    "FluentCorpus",
                ],
            },
            {
                "title": "Readers",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # alto
                    "ALTOReader",
                    # audio
                    "AudioReader",
                    # chm
                    "CHMReader",
                    # code
                    "CodeReader",
                    "LANGUAGES",
                    # custom
                    "CustomReader",
                    "normalize_extractor_output",
                    # email
                    "EmailReader",
                    # epub
                    "EPUBReader",
                    # image
                    "ImageReader",
                    # lean
                    "LEAN_FLAGS",
                    "LeanReader",
                    # mhtml
                    "MHTMLReader",
                    # notebook
                    "NotebookReader",
                    # office
                    "OfficeReader",
                    # pdf
                    "PDFReader",
                    # structured
                    "JSONReader",
                    "TOMLReader",
                    "YAMLReader",
                    # subtitle
                    "SubtitleReader",
                    # table
                    "CSVReader",
                    # text
                    "MarkdownReader",
                    "ReSTReader",
                    "TextReader",
                    # vidoe
                    "VideoReader",
                    # web
                    "HTMLReader",
                    "WebReader",
                    "YouTubeReader",
                    # xml
                    "TEIReader",
                    "XMLReader",
                    # "XmlSecurityError",
                    # "hardened_lxml_parser",
                    # "parse_stdlib_secure",
                    # zip
                    "ArchiveBudgetError",
                    "ArchiveNestingError",
                    "ZipReader",
                    # tar
                    "TarReader",
                ],
                # for inheritance-diagram
                "classes": [
                    "MarkdownReader",
                    "CustomReader",
                ],
            },
            {
                "title": "Registry",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "ComponentRegistry",
                    "registry",
                ],
            },
            # {
            #     "title": "Resources (NLTK)",
            #     # "description": (
            #     #     _get_submodule("scikitplot.corpus", "__init__")
            #     # ),
            #     "autosummary": [
            #         # "ResourceUnavailableError",
            #         # "downloads_allowed",
            #         # "ensure_nltk_resource",
            #         # "nltk_resource_available",
            #     ],
            # },
            {
                "title": "Retrieval Response",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "LegKind",
                    "LegOutcome",
                    "LegStatus",
                    "RetrievalResponse",
                    "RetrievalStatus",
                ],
            },
            {
                "title": "Retriever",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "DenseRetriever",
                    "FusedItem",
                    "FusionContribution",
                    "FusionPolicy",
                    "GraphRetriever",
                    "LegContribution",
                    "LegResult",
                    "LexicalRetriever",
                    "LogOddsContribution",
                    "LogOddsFusedItem",
                    "LogOddsFusion",
                    "LogOddsFusionResult",
                    "CUT_MODES",
                    "CachedSearch",
                    "CutPolicy",
                    "CutResult",
                    "PROBABILITY_FUSION_LEGS",
                    "ProbabilityFusion",
                    "Retriever",
                    "SectionHit",
                    "SectionRetriever",
                    "fuse_by_rank",
                ],
            },
            {
                "title": "Retrieval Execution Plan",
                "autosummary": [
                    "CharBudgetCompressor",
                    "ContextPassage",
                    "CrossEncoderReranker",
                    "ExecutionResult",
                    "PlannedHit",
                    "RetrievalExecutionPlan",
                    "StageBudget",
                    "StageKind",
                    "StageOutcome",
                    "StageStatus",
                ],
            },
            {
                "title": "Corrective Retrieval",
                "autosummary": [
                    "CorrectionResult",
                    "CorrectionRound",
                    "CorrectionVerdict",
                    "CorrectiveRetrieval",
                    "EvidenceGrade",
                    "GradeResult",
                    "TermCoverageGrader",
                ],
            },
            {
                "title": "Runtime Policy",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "RuntimeCorpus",
                    "RuntimePolicy",
                    "materialize_plan",
                    "runtime_policy",
                    # _access: what a client of a served corpus may see
                    "AccessPolicy",
                    "AccessPolicyTemplate",
                    "access_policy",
                    # _policies: every policy of a corpus in one bundle
                    "CorpusPolicyBundle",
                    "corpus_policy_bundle",
                ],
            },
            {
                "title": "Optional Backend Policy",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _backends: which optional backend runs, in what order
                    "BackendCandidate",
                    "BackendOutcome",
                    "BackendPlan",
                    "BackendPolicy",
                    "BackendSkip",
                    "BackendStatus",
                    "backend_policy",
                    "plan_backend_chain",
                    "run_backend_chain",
                    # _readers._whisper: speech-recognition backends
                    "ASRBackend",
                    "ASRRequest",
                    "WHISPER_MODELS",
                    "asr_segment_metadata",
                    "plan_whisper_backends",
                    "transcribe_whisper",
                ],
            },
            {
                "title": "Samples for Corpus Usage",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "HAMLET_TEXT",
                ],
            },
            {
                "title": "Schema",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # Enumerations
                    "SectionType",
                    "ChunkingStrategy",
                    "ExportFormat",
                    "SourceType",
                    "MatchMode",
                    # New enumerations
                    "Modality",
                    "ErrorPolicy",
                    # Core document type
                    "CorpusDocument",
                    # Bulk helpers
                    "documents_to_pandas",
                    "documents_to_polars",
                ],
            },
            {
                "title": "Similarity Backend",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # _backends
                    "DEFAULT_BACKEND_ORDER",
                    "AnnoyBackend",
                    "BruteForceBackend",
                    "FaissBackend",
                    "FallbackRefusedError",
                    "VectorIndexBackend",
                    "VoyagerBackend",
                    "list_available_backends",
                    "select_backend",
                    # _similarity
                    "RetrievalConfig",
                    "RetrievalHit",
                    "RetrievalIndex",
                    # _pairwise (rankers for CustomRetrievalIndex)
                    "LevenshteinRanker",
                    "PairwiseRanker",
                    "make_levenshtein_ranker",
                    "make_pairwise_ranker",
                ],
                # for inheritance-diagram
                "classes": [
                    "LevenshteinRanker",
                    "PairwiseRanker",
                ],
            },
            {
                "title": "Source",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "CorpusSource",
                    "SourceEntry",
                    "SourceKind",
                ],
            },
            {
                "title": "Storage",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "FilterSupport",
                    "InMemoryStorage",
                    "JSONLStorage",
                    "QueryResult",
                    "SQLiteStorage",
                    "StorageBase",
                    "StorageQuery",
                ],
                # for inheritance-diagram
                "classes": [
                    "InMemoryStorage",
                    "SQLiteStorage",
                ],
            },
            {
                "title": "Type Contracts",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    # Aliases
                    "MetadataDict",
                    "CharOffset",
                    "TokenId",
                    "BowVector",
                    "EmbeddingVector",
                    # Enumerations
                    "DocumentStatus",
                    "ContentType",
                    "StorageBackend",
                    "NormalizerType",
                    # Core containers
                    "Chunk",
                    "ChunkResult",
                    # Abstract configs
                    "ChunkerConfig",
                    "SourceConfig",
                    "NormalizerConfigBase",
                    "StorageConfig",
                    # Pipeline
                    "PipelineStep",
                    "PipelineConfig",
                    # Embedding / retrieval
                    "EmbeddedChunk",
                    "RetrievalQuery",
                    "ChunkHit",
                    # Storage
                    "CorpusRecord",
                    # Protocols
                    "ChunkerProtocol",
                    "NormalizerProtocol",
                    "SourceProtocol",
                    "StorageProtocol",
                    # Registry
                    "ChunkerRegistration",
                    # Validation
                    "ValidationError",
                    "ValidationResult",
                    # LLM training
                    "TrainingExample",
                    "TrainingDataset",
                    # MCP
                    "ToolCallInput",
                    "ToolCallResult",
                    # Multilang / preprocessing (Layer 0–3)  # noqa: RUF003
                    "SemantemeInfo",
                    "PreprocessingStep",
                    "PreprocessingTrace",
                    "MultilangChunkMeta",
                ],
            },
            {
                "title": "URL Handler",
                # "description": (
                #     _get_submodule("scikitplot.corpus", "__init__")
                # ),
                "autosummary": [
                    "URLKind",
                    "classify_url",
                    "download_url",
                    "infer_extension",
                    "probe_url_kind",
                    "resolve_url",
                ],
            },
        ],
    },
    "scikitplot.cython": {
        "short_summary": "A small runtime Cython devkit with caching, pinning, GC, and templates.",
        "description": _get_guide("cython-index"),
        "sections": [
            {
                "title": "API Stability",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "API_STABILITY",
                    "Stability",
                    "api_stability",
                    "list_api",
                ],
            },
            # {
            #     "title": "Build Budget",
            #     # "description": (
            #     #     _get_submodule("scikitplot.cython", "__init__")
            #     # ),
            #     "autosummary": [
            #         # "BoundedBuffer",
            #         # "BuildBudget",
            #         # "BuildDiagnostic",
            #         # "BuildTimeoutError",
            #         # "run_with_deadline",
            #     ],
            # },
            {
                "title": "Build an Extension Module (PKG/MOD)",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "DEFAULT_COMPILER_DIRECTIVES",
                    "build_extension_module",
                    "build_extension_module_result",
                    "build_extension_package_from_code_result",
                    "build_extension_package_from_paths_result",
                ],
            },
            {
                "title": "Cache Management",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "CACHE_SCHEMA_VERSION",
                    "CacheEntry",
                    "PackageCacheEntry",
                    "find_entries_by_name",
                    "find_entry_by_key",
                    "find_package_entry_by_key",
                    "is_meta_schema_compatible",
                    "is_valid_key",
                    "iter_all_entry_dirs",
                    "iter_cache_entries",
                    "iter_package_entries",
                    "make_cache_key",
                    "meta_schema_version",
                    "peek_cache_dir",
                    "read_meta",
                    "register_artifact_path",
                    "resolve_cache_dir",
                    "runtime_fingerprint",
                    "source_digest",
                    "write_meta",
                ],
            },
            {
                "title": "Custom Compiler Protocol",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    # Protocol + registry
                    "CustomCompilerProtocol",
                    "CompilerRegistry",
                    "register_compiler",
                    "get_compiler",
                    "list_compilers",
                    # Versioned capability descriptor
                    "CompilerCapabilities",
                    "compiler_capabilities",
                    "COMPILER_SPEC_VERSION",
                    # Prereq validators
                    "pure_python_prereqs",
                    "cython_cpp_prereqs",
                    "full_stack_prereqs",
                    "pybind11_only_prereqs",
                    "c_api_prereqs",
                    # Helpers
                    "pybind11_include",
                    "numpy_include",
                    "collect_c_api_sources",
                    "collect_header_dirs",
                    # Built-in custom compilers
                    "PybindCompiler",
                    "CApiCompiler",
                ],
            },
            {
                "title": "Cache Management Utilities",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "cache_stats",
                    "gc_cache",
                ],
            },
            {
                "title": "Loader Extension Module",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "import_extension",
                    "import_extension_from_bytes",
                    "import_extension_from_path",
                ],
            },
            {
                "title": "Locker Cross-platform Build",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "build_lock",
                ],
            },
            {
                "title": "Pins/Aliases Registry",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "PinRegistryError",
                    "list_pins",
                    "pin",
                    "resolve_pinned_key",
                    "unpin",
                ],
            },
            {
                "title": "Profile Preset Builder",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "AppliedProfile",
                    "PlatformCapabilities",
                    "ProfileDefaults",
                    "ResolvedToolchain",
                    "RuntimeCapabilities",
                    "UnsupportedRuntimeError",
                    "apply_profile",
                    "check_runtime_supported",
                    "is_windows",
                    "platform_capabilities",
                    "resolve_profile",
                    "resolved_toolchain",
                    "runtime_capabilities",
                ],
            },
            {
                "title": "Public API",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "build_package_from_code",
                    "build_package_from_code_result",
                    "build_package_from_paths",
                    "build_package_from_paths_result",
                    "check_build_prereqs",
                    "compile_and_load",
                    "compile_and_load_result",
                    "cython_import",
                    "cython_import_all",
                    "cython_import_all_result",
                    "cython_import_result",
                    "export_cached",
                    "get_cache_dir",
                    "import_artifact_bytes",
                    "import_artifact_path",
                    "import_cached",
                    "import_cached_by_name",
                    "import_cached_package",
                    "import_cached_package_result",
                    "import_cached_result",
                    "import_pinned",
                    "import_pinned_result",
                    "list_cached",
                    "list_cached_packages",
                    "purge_cache",
                    "register_cached_artifact_bytes",
                    "register_cached_artifact_path",
                ],
            },
            {
                "title": "Result Types",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "BatchBuildError",
                    "BatchBuildResult",
                    "BatchFailure",
                    "BuildResult",
                    "CacheGCResult",
                    "CacheStats",
                    "PackageBuildResult",
                ],
            },
            {
                "title": "Security Guards",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "DEFAULT_SECURITY_POLICY",
                    "RELAXED_SECURITY_POLICY",
                    "SecurityError",
                    "SecurityPolicy",
                    "is_safe_compiler_arg",
                    "is_safe_macro_name",
                    "is_safe_path",
                    "validate_build_inputs",
                ],
            },
            {
                "title": "Template and Workflow Assets",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "TEMPLATE_SCHEMA_VERSION",
                    "TemplateInfo",
                    "TemplateValidationError",
                    "build_package_example",
                    "build_package_example_result",
                    "compile_template",
                    "compile_template_result",
                    "copy_workflow",
                    "generate_sphinx_template_docs",
                    "get_package_example_path",
                    "get_template_path",
                    "get_workflow_path",
                    "list_package_examples",
                    "list_templates",
                    "list_workflows",
                    "load_package_example_metadata",
                    "load_template_metadata",
                    "read_template",
                    "read_template_info",
                    "template_root",
                    "validate_template_info",
                    "verify_template_assets",
                    "workflow_cli_template_path",
                ],
            },
            {
                "title": "Small utilities",
                # "description": (
                #     _get_submodule("scikitplot.cython", "__init__")
                # ),
                "autosummary": [
                    "sanitize",
                ],
            },
        ],
    },
    "scikitplot.datasets": {
        "short_summary": "Utilities to load popular datasets and artificial data generators.",
        # "description": _get_guide("datasets-index"),
        "sections": [
            {
                "title": "Load an example dataset",
                "description": (
                    _get_submodule("scikitplot.datasets", "_load_dataset")
                    # + "\n\n" +
                    # _get_guide("datasets-index")
                ),
                "autosummary": [
                    "get_data_home",
                    "get_dataset_names",
                    "load_dataset",
                ],
            },
        ],
    },
    "scikitplot.decile": {
        "short_summary": "Predictive model insights",
        "description": _get_guide("decile-index"),
        "sections": [
            {
                "title": "Key To DataScience: kds",
                "description": (
                    _get_submodule("scikitplot.decile", "kds")
                    + "\n\n" +
                    _get_guide("decile-kds-index")
                ),
                "autosummary": [
                    "kds.print_labels",
                    "kds.decile_table",
                    "kds.plot_cumulative_gain",
                    "kds.plot_lift",
                    "kds.plot_lift_decile_wise",
                    "kds.plot_ks_statistic",
                    "kds.report",
                ],
            },
            {
                "title": "ModelPlotPy Initializer object",
                "description": (
                    _get_submodule("scikitplot.decile", "modelplotpy")
                    # + "\n\n" +
                    # _get_guide("decile-modelplotpy-index", "decile-modelplotpy-financial-index")
                ),
                "autosummary": [
                    # Initialize modelplotpy object
                    "modelplotpy.ModelPlotPy",
                ],
            },
            {
                "title": "ModelPlotPy Initializer object",
                "description": (
                    _get_submodule("scikitplot.decile", "_decile_modelplotpy")
                    + "\n\n" +
                    _get_guide("decile-modelplotpy-index", "decile-modelplotpy-financial-index")
                ),
                "autosummary": [
                    # Initialize modelplotpy object
                    "ModelPlotPy",
                    "summarize_selection",
                ],
            },
            {
                "title": "(Cumulative) Gains, Lift and Response Plots",
                # "description": None,
                "description": _get_guide("decile-modelplotpy-index"),
                "autosummary": [
                    # (Cumulative) Gains, Lift and Response Plots
                    "plot_response",
                    "plot_cumresponse",
                    "plot_cumlift",
                    "plot_cumgains",
                    "plot_all",
                ],
            },
            {
                "title": "Business-savvy Financial Insight Plots",
                "description": _get_guide("decile-modelplotpy-financial-index"),
                "autosummary": [
                    # Business-savvy financial plots
                    "plot_costsrevs",
                    "plot_profit",
                    "plot_roi",
                ],
            },
        ],
        # Subpackages: their members are documented above ("kds.x", ...).
        "generator": {"ignore": ["kds", "modelplotpy"]},
    },
    "scikitplot.exceptions": {
        "short_summary": "Exceptions and warnings.",
        "description": None,
        "sections": [
            {
                "title": "Errors",
                "autosummary": [
                    "ScikitplotException",
                    "CommandError",
                    "ExecutionException",
                    "InvalidUrlException",
                    "MissingConfigException",
                    "ScikitplotTracingException",
                    "ScikitplotTraceDataException",
                    "ScikitplotTraceDataCorrupted",
                    "ScikitplotTraceDataNotFound",
                ],
            },
            {
                "title": "Numerical errors",
                "autosummary": [
                    "AxisError",
                    "DTypePromotionError",
                    "TooHardError",
                ],
            },
            {
                "title": "Warnings",
                "autosummary": [
                    "ScikitplotWarning",
                    "ScikitplotUserWarning",
                    "ScikitplotDeprecationWarning",
                    "ScikitplotPendingDeprecationWarning",
                    "ScikitplotBackwardsIncompatibleChangeWarning",
                    "DuplicateRepresentationWarning",
                    "ComplexWarning",
                    "ModuleDeprecationWarning",
                    "RankWarning",
                    "VisibleDeprecationWarning",
                ],
            },
        ],
    },
    "scikitplot.experimental": {
        "short_summary": "Experimental tools/modules.",
        "description": _get_guide("experimental-index"),
        "sections": [
            {
                # "title": None,
                # "description": None,
                "description": (
                    _get_submodule("scikitplot.experimental", "__init__")
                    # + "\n\n" +
                    # _get_guide("experimental-index")
                ),
                "autosummary": [
                    "enable_ann_imputer",
                ],
            },
            {
                "title": "sklearn's pipeline.",
                "description": (
                    _get_submodule("scikitplot.experimental", "pipeline")
                    + "\n\n" +
                    _get_guide("pipeline-index")
                ),
                "autosummary": [
                    # "pipeline",
                    "pipeline.pipeline",
                ],
            },
            {
                "title": "Musical note handling, synthesis, and notation.",
                "description": (
                    _get_submodule("scikitplot.experimental", "_doremi")
                    + "\n\n" +
                    _get_guide("doremi-index")
                ),
                "autosummary": [
                    # "_doremi",
                    "_doremi.ENVELOPES",
                    "_doremi.compose_as_waveform",
                    "_doremi.play_waveform",
                    "_doremi.plot_waveform",
                    "_doremi.save_waveform",
                    "_doremi.save_waveform_as_mp3",
                    "_doremi.sheet_to_note",
                    "_doremi.sheet_converter",
                    "_doremi.serialize_sheet",
                    "_doremi.export_sheet",
                ],
            },
        ],
    },
    "scikitplot._externals": {
        "short_summary": "External Python modules.",
        "description": _get_guide("externals_-index"),
        "sections": [
            {
                "title": "Sphinx Extensions",
                "description": (
                    _get_submodule("scikitplot._externals", "_sphinx_ext")
                    + "\n\n" +
                    _get_guide("externals_-sphinx_ext_-index")
                ),
                "autosummary": [
                    "_sphinx_ext._sphinx_ai_assistant",
                ],
            },
            {
                "title": "Sphinx AI Extension",  # ✨
                "description": (
                    _get_submodule("scikitplot._externals", "_sphinx_ext._sphinx_ai_assistant")
                    + "\n\n" +
                    _get_guide("externals_-sphinx_ext_-sphinx_ai_assistant_-index")
                ),
                "autosummary": [
                    "_sphinx_ext._sphinx_ai_assistant.add_ai_assistant_context",
                    "_sphinx_ext._sphinx_ai_assistant.generate_llms_txt",
                    "_sphinx_ext._sphinx_ai_assistant.generate_llms_txt_standalone",
                    "_sphinx_ext._sphinx_ai_assistant.generate_markdown_files",
                    "_sphinx_ext._sphinx_ai_assistant.html_to_markdown",
                    "_sphinx_ext._sphinx_ai_assistant.html_to_markdown_converter",
                    "_sphinx_ext._sphinx_ai_assistant.process_html_directory",
                ],
            },
        ],
    },
    "scikitplot._ipymagic": {
        "short_summary": "IPython/Jupyter magics for the scikitplot command line and profiling.",
        "description": _get_guide("ipymagic-index"),
        "sections": [
            {
                "title": "Notebook magics: extension",
                # %load_ext scikitplot (or scikitplot._ipymagic)
                "autosummary": [
                    "load_ipython_extension",
                    "unload_ipython_extension",
                ],
                # for inheritance-diagram
                "classes": [],
            },
            {
                "title": "Notebook magics: commands",
                # %scikitplot / %%scikitplot, usable from plain Python too
                "autosummary": [
                    "run_command",
                    "split_line",
                    "route",
                    "wants_json",
                    "complete",
                    "Route",
                    "CommandResult",
                    "MagicSettings",
                ],
                # for inheritance-diagram
                "classes": [
                    "Route",
                    "CommandResult",
                    "MagicSettings",
                ],
            },
            {
                "title": "Notebook magics: profiling",
                # %scikitplot_profile / %%scikitplot_profile
                "autosummary": [
                    "profile_code",
                    "profiler_busy_reason",
                    "ProfileResult",
                    "ProfileRow",
                ],
                # for inheritance-diagram
                "classes": [
                    "ProfileResult",
                    "ProfileRow",
                ],
            },
            {
                "title": "Notebook magics: errors",
                "autosummary": [
                    "IpyMagicError",
                    "MagicUsageError",
                    "CommandFailedError",
                    "ProfilerBusyError",
                    "CapabilityMissingError",
                ],
                # for inheritance-diagram
                "classes": [
                    "IpyMagicError",
                    "MagicUsageError",
                    "CommandFailedError",
                    "ProfilerBusyError",
                    "CapabilityMissingError",
                ],
            },
        ],
    },
    "scikitplot.externals": {
        "short_summary": "External Python modules.",
        "description": _get_guide("externals-index"),
        "sections": [
            {
                "title": "data-apis array_api_compat as submodule.",
                "description": (
                    _get_submodule("scikitplot.externals", "array_api_compat")
                    + "\n\n" +
                    _get_guide("externals-array_api_compat-index")
                ),
                "autosummary": [
                    "array_api_compat",
                ],
            },
            {
                "title": "data-apis array_api_extra as submodule.",
                "description": (
                    _get_submodule("scikitplot.externals", "array_api_extra")
                    + "\n\n" +
                    _get_guide("externals-array_api_extra-index")
                ),
                "autosummary": [
                    "array_api_extra",
                ],
            },
            {
                "title": "Real probability scales for matplotlib.",
                "description": (
                    _get_submodule("scikitplot.externals", "_probscale")
                    + "\n\n" +
                    _get_guide("externals-probscale-index")
                ),
                "autosummary": [
                    # "_probscale",
                    "_probscale.ProbScale",
                    "_probscale.probplot",
                    "_probscale.plot_pos",
                    "_probscale.fit_line",
                ],
            },
            {
                "title": "Seaborn as submodule.",
                "description": (
                    _get_submodule("scikitplot.externals", "_seaborn")
                    + "\n\n" +
                    _get_guide("externals-seaborn-index")
                ),
                "autosummary": [
                    "_seaborn",
                ],
            },
            {
                "title": "Matplotlib Sphinxext Ext.",
                "description": (
                    _get_submodule("scikitplot.externals", "_sphinxext")
                    + "\n\n" +
                    _get_guide("externals-sphinxext-index")
                ),
                "autosummary": [
                    "_sphinxext",
                    "_sphinxext.figmpl_directive",
                    "_sphinxext.mathmpl",
                    "_sphinxext.plot_directive",
                    "_sphinxext.roles",
                    "_sphinxext.sphinx_tabs_patch",
                ],
            },
            {
                "title": "Tweedie Family.",
                "description": (
                    _get_submodule("scikitplot.externals", "_tweedie")
                    + "\n\n" +
                    _get_guide("externals-tweedie-index")
                ),
                "autosummary": [
                    "_tweedie",
                    "_tweedie.tweedie",
                    "_tweedie.tweedie_gen",
                ],
            },
        ],
    },
    "scikitplot.feature_selection": {
        "short_summary": "Feature profiling, policy-backed assessments, pipeline lineage and drift.",
        "description": _get_guide("feature_selection-index"),
        "sections": [
            {
                "title": "Profiling and the fitted schema",
                "autosummary": [
                    "profile_features",
                    "FeatureSchema",
                    "FeatureSpec",
                    "FeatureStats",
                ],
            },
            {
                "title": "Policy and configuration",
                "autosummary": [
                    "FeaturePolicy",
                    "ColumnRule",
                    "AssessmentSpec",
                    "BinningPolicy",
                    "DriftPolicy",
                    "DEFAULT_ASSESSMENTS",
                    "load_policy",
                    "dump_policy",
                ],
            },
            {
                "title": "Assessments",
                "autosummary": [
                    "Assessment",
                    "AssessmentContext",
                    "AssessmentOutcome",
                    "AssessmentProvider",
                    "AssessmentRegistry",
                    "default_registry",
                    "register_assessment",
                    "list_assessment_providers",
                ],
            },
            {
                "title": "Binning",
                "autosummary": [
                    "BinningRecommendation",
                    "knuth_bin_count",
                    "make_kbins_discretizer",
                ],
            },
            {
                "title": "Scikit-learn estimators",
                "autosummary": [
                    "FeatureProfiler",
                    "FeatureFilter",
                    "FeatureColumnSelector",
                    "FeatureRenamer",
                    "RenamePlan",
                ],
                "classes": [
                    "FeatureProfiler",
                    "FeatureFilter",
                    "FeatureRenamer",
                ],
            },
            {
                "title": "Pipeline lineage",
                "autosummary": [
                    "trace_pipeline",
                    "FeatureLineage",
                    "FeatureMapping",
                    "Attribution",
                ],
            },
            {
                "title": "Drift",
                "autosummary": [
                    "ReferenceProfile",
                    "FeatureReference",
                    "plot_drift",
                    "plot_drift_over_time",
                    "plot_feature_drift",
                ],
            },
            {
                "title": "Columns against a yes/no target",
                "autosummary": [
                    "univariate_auc",
                    "UnivariateAUCResult",
                    "plot_univariate_auc",
                ],
            },
            {
                "title": "Analysis routing",
                "autosummary": [
                    "analysis_plan",
                    "recommend_treatments",
                    "treatment_groups",
                    "DEFAULT_ANALYSIS_RULES",
                ],
            },
            {
                "title": "Vocabularies and errors",
                "autosummary": [
                    "AssessmentState",
                    "DtypeFamily",
                    "FeatureKind",
                    "FeatureRole",
                    "LineageQuality",
                    "Relation",
                    "FeatureSelectionError",
                    "PolicyError",
                    "SchemaMismatchError",
                    "SchemaMismatchWarning",
                    "IncompatibleSchemaError",
                    "LineageError",
                ],
            },
        ],
    },
    "scikitplot.impute": {
        "short_summary": "Missing value imputation.",
        "description": _get_guide("impute-index"),
        "sections": [
            {
                "title": "Approximate K-nearest-neighbours (KNN) imputation.",
                "description": (
                    _get_submodule("scikitplot.impute", "_ann")
                    + "\n\n" +
                    _get_guide("ann_imputer-index")
                ),
                "autosummary": [
                    "_ann.ANNImputer",
                ],
                # for inheritance-diagram
                "classes": [
                    "_ann.ANNImputer",
                ],
            },
            {
                "title": "Re-exported scikit-learn imputers.",
                "autosummary": [
                    "MissingIndicator",
                    "SimpleImputer",
                ],
            },
        ],
    },
    "scikitplot.lean": {
        "short_summary": "Evidence on Lean projects: dossiers, project summaries and discovery, read from source text.",
        "description": _get_guide("lean-index"),
        "sections": [
            {
                "title": "Index and evidence",
                "autosummary": [
                    "LeanIndex",
                ],
                # for inheritance-diagram
                "classes": [
                    "LeanIndex",
                ],
            },
            {
                "title": "Tools for an agent",
                "autosummary": [
                    "lean_toolset",
                ],
            },
            {
                "title": "Reading files one at a time",
                "autosummary": [
                    "defined_commands",
                ],
            },
            {
                "title": "Audit flags",
                "autosummary": [
                    "AUDIT_FLAGS",
                    "LEAN_FLAGS",
                ],
            },
        ],
    },
    "scikitplot.levenshtein": {
        "short_summary": "Levenshtein edit distance, normalized similarity.",
        "description": _get_guide("levenshtein-index"),
        "sections": [
            {
                "title": "Backend-neutral Levenshtein edit distance helpers.",
                # "description": (
                #     _get_submodule("scikitplot.levenshtein", "__init__")
                #     + "\n\n" +
                #     _get_guide("levenshtein-index")
                # ),
                "autosummary": [
                    "BackendInfo",
                    "Match",
                    "available_backends",
                    "backend_info",
                    "closest",
                    "distance",
                    "normalized_distance",
                    "normalized_similarity",
                    "rank",
                    "similarity",
                ],
                # for inheritance-diagram
                "classes": [],
            },
            {
                "title": "Distances for rows of numbers (dynamic time warping).",
                "description": _get_guide("levenshtein-dtw"),
                "autosummary": [
                    "dtw_distance",
                    "dtw_pairwise",
                    "dtw_path",
                ],
                # for inheritance-diagram
                "classes": [],
            },
        ],
    },
    "scikitplot.logging": {
        "short_summary": "Scikit-plots Logging.",
        "description": _get_guide("logging-index"),
        "sections": [
            {
                "title": "Logging Levels",
                "description": None,
                "autosummary": [
                    "CRITICAL",
                    "DEBUG",
                    "ERROR",
                    "FATAL",
                    "INFO",
                    "NOTSET",
                    "WARN",
                    "WARNING",
                ],
            },
            {
                "title": "Logging Helpers",
                "description": None,
                "autosummary": [
                    "AlwaysStdErrHandler",
                    "GoogleLogFormatter",
                    "getEffectiveLevel",
                    "get_logger",
                    "get_verbosity",
                    "setLevel",
                    "set_verbosity",
                ],
            },
            {
                "title": "Standard Library Compatibility",
                "description": (
                    "Re-exported from :mod:`logging` so this module can be "
                    "used as a drop-in replacement."
                ),
                "autosummary": [
                    "BASIC_FORMAT",
                    "Filter",
                    "Formatter",
                    "Handler",
                    "LogRecord",
                    "Logger",
                    "NullHandler",
                    "StreamHandler",
                    "getLevelName",
                    "getLogger",
                ],
            },
            {
                "title": "Log the Message",
                "description": "Log the message at a predefined logging level.",
                "autosummary": [
                    "log",
                    "log_every_n",
                    "log_first_n",
                    "log_if",
                    "vlog",
                    "debug",
                    "info",
                    "warning",
                    "warn",
                    "error",
                    "error_log",
                    "exception",
                    "TaskLevelStatusMessage",
                    "critical",
                    "fatal",
                ],
            },
        ],
    },
    "scikitplot.mcp": {
        "short_summary": "MCP utilities for documentation retrieval and programmatic integrations.",
        "description": _get_guide("mcp-index"),
        "sections": [
            {
                "title": "MCP: Capabilities",
                # "description": _get_guide("mcp-index"),
                "autosummary": [
                    "assert_capability_vocabulary_matches_corpus",
                    "effective_server_capabilities",
                    "server_capabilities",
                    "server_runtime_status",
                ],
                # for inheritance-diagram
                "classes": [],
            },
            {
                "title": "MCP: Core",
                # "description": _get_guide("mcp-index"),
                "autosummary": [
                    "DOC_ID_RE",
                    "MAX_CHUNK_CHARS",
                    "MAX_QUERY_CHARS",
                    "MAX_RESOURCE_CHARS",
                    "MAX_RESULTS",
                    "RESOURCE_METADATA_ALLOWANCE",
                    "DocsRetriever",
                    "RetrievedChunk",
                    "SearchCoordinator",
                    "build_search_docs_result",
                    "is_valid_doc_id",
                ],
                # for inheritance-diagram
                "classes": [
                    "DocsRetriever",
                    "RetrievedChunk",
                    "SearchCoordinator",
                ],
            },
            {
                "title": "MCP: Corpus Index Retriever",
                # "description": _get_guide("mcp-index"),
                "autosummary": [
                    "CorpusAnnoyRetriever",
                    "CorpusIndexRetriever",
                    "Embedder",
                    "VectorIndex",
                ],
                # for inheritance-diagram
                "classes": [
                    "CorpusAnnoyRetriever",
                    "CorpusIndexRetriever",
                ],
            },
            {
                "title": "MCP: Corpus Hybrid Retriever",
                # "description": _get_guide("mcp-index"),
                "autosummary": [
                    "DEFAULT_RRF_K",
                    "Bm25Retriever",
                    "HybridRetriever",
                    "reciprocal_rank_fusion",
                ],
                # for inheritance-diagram
                "classes": [
                    "Bm25Retriever",
                    "HybridRetriever",
                ],
            },
            {
                "title": "MCP: Demo",
                # "description": _get_guide("mcp-index"),
                "autosummary": [
                    "DemoDocument",
                    "InMemoryBm25Retriever",
                    "builtin_demo_retriever",
                ],
                # for inheritance-diagram
                "classes": [],
            },
            {
                "title": "MCP: Outcome",
                # "description": _get_guide("mcp-index"),
                "autosummary": [
                    "CANCELLED",
                    "DEGRADED",
                    "EMPTY",
                    "FAILED",
                    "SUCCESS",
                    "LegRecord",
                    "RetrievalOutcome",
                    "assert_matches_corpus",
                    "to_corpus_status",
                ],
                # for inheritance-diagram
                "classes": [
                    "LegRecord",
                    "RetrievalOutcome",
                ],
            },
            {
                "title": "MCP: Server",
                # "description": _get_guide("mcp-index"),
                "autosummary": [
                    "CitationOutput",
                    "SearchDocsOutput",
                    "SearchService",
                    "create_server",
                ],
                # for inheritance-diagram
                "classes": [],
            },
            {
                "title": "MCP: Command Line and Validation",
                "autosummary": [
                    "RuntimeConfig",
                    "main",
                    "require_count",
                    "require_index",
                ],
            },
        ],
        # The distribution version is metadata, not an API object.
        "generator": {"ignore": ["__version__"]},
    },
    "scikitplot.memmap": {
        "short_summary": "Cross-platform memory mapping module.",
        "description": _get_guide("memmap-index"),
        "sections": [
            {
                "title": "MemMap: file-backed or anonymous memory mapping.",
                "description": (
                    # _get_submodule("scikitplot.memmap", "_memmap.mem_map")
                    # + "\n\n" +
                    _get_guide("memmap-index")
                ),
                "autosummary": [
                    'MemoryMap',
                    'mmap_region',
                ],
                # for inheritance-diagram
                "classes": [
                    "MemoryMap",
                ],
            },
        ],
    },
    "scikitplot.mlflow": {
        "short_summary": "Missing value imputation.",
        "description": _get_guide("mlflow-index"),
        "sections": [
            {
                "title": "Cli Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "DEFAULT_MLFLOW_SERVER_FLAGS",
                    "MlflowServerCliCaps",
                    "ensure_flags_supported",
                    "get_mlflow_server_cli_caps",
                ],
            },
            {
                "title": "Compat Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "import_mlflow",
                    "resolve_download_artifacts",
                ],
            },
            {
                "title": "Config Helper",
                "description": (
                    _get_submodule("scikitplot.mlflow", "_config")
                    + "\n\n" +
                    _get_guide("mlflow-index")
                ),
                "autosummary": [
                    "ServerConfig",
                    "SessionConfig",
                ],
            },
            {
                "title": "Container Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "running_in_docker",
                ],
            },
            {
                "title": "Customization Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "MlflowProvider",
                    "get_provider",
                    "set_provider",
                    "use_provider",
                ],
            },
            {
                "title": "Env Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "EnvSnapshot",
                    "apply_env",
                    "parse_dotenv",
                ],
            },
            {
                "title": "Error Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "MlflowCliIncompatibleError",
                    "MlflowIntegrationError",
                    "MlflowNotInstalledError",
                    "MlflowServerStartError",
                    "SecurityPolicyViolationError",
                ],
            },
            {
                "title": "Facade Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "ArtifactsFacade",
                    "ModelsFacade",
                ],
            },
            {
                "title": "Project Helper",
                "description": (
                    _get_submodule("scikitplot.mlflow", "_project")
                    + "\n\n" +
                    _get_guide("mlflow-index")
                ),
                "autosummary": [
                    "DEFAULT_PROJECT_MARKERS",
                    "ProjectConfig",
                    "dump_project_config_yaml",
                    "ensure_local_store_layout",
                    "find_project_root",
                    "get_project_markers",
                    "load_project_config",
                    "load_project_config_toml",
                    "load_project_config_yaml",
                    "normalize_mlflow_store_values",
                    "project_markers",
                    "set_project_markers",
                ],
            },
            {
                "title": "Readiness Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "wait_tracking_ready",
                ],
            },
            {
                "title": "Security Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "DEFAULT_SECURITY_POLICY",
                    "RELAXED_SECURITY_POLICY",
                    "SecurityPolicy",
                    "get_security_policy",
                    "security_policy",
                    "set_security_policy",
                ],
            },
            {
                "title": "Server Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "SpawnedServer",
                    "build_server_args",
                    "build_server_command",
                    "interpreter_scripts_env",
                    "spawn_server",
                ],
            },
            {
                "title": "Session Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "MlflowHandle",
                    "session",
                    "session_from_file",
                    "session_from_toml",
                ],
            },
            {
                "title": "Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "MlflowVersion",
                    "is_mlflow_installed",
                    "mlflow_version",
                ],
            },
            {
                "title": "Workflow Helper",
                # "description": (
                #     _get_submodule("scikitplot.mlflow", "__init__")
                # ),
                "autosummary": [
                    "WorkflowPaths",
                    "builtin_config_path",
                    "default_project_paths",
                    "export_builtin_config",
                    "patch_experiment_name_in_toml",
                    "run_demo",
                    "workflow",  # alias for run_demo
                ],
            },
        ],
    },
    "scikitplot.nc": {
        "short_summary": "High-performance Numerical Functions",
        "description": _get_guide("nc-index"),
        "sections": [
            {
                "title": "NumCpp Library Header",
                "description": None,
                "autosummary": [
                    "get_include",
                ],
            },
            {
                "title": "Linear Algebra Functions",
                "description": None,
                "autosummary": [
                    "dot",
                ],
            },
        ],
    },
    "scikitplot.preprocessing": {
        "short_summary": "Extended sklearn preprocessing.",
        "description": _get_guide("preprocessing-index"),
        "sections": [
            {
                "title": "Extended sklearn feature preprocessing.",
                # "description": (
                #     _get_submodule("scikitplot.preprocessing", "_get_dummies")
                #     + "\n\n" +
                #     _get_guide("get_dummies-index")
                # ),
                "autosummary": [
                    "DummyCodeEncoder",
                    "GetDummies",
                ],
                # for inheritance-diagram
                "classes": [
                    "DummyCodeEncoder",
                    "GetDummies",
                ],
            },
        ],
    },
    "scikitplot.random": {
        "short_summary": "Random Number Generation (Numpy-Like :class:`~numpy.random.Generator`).",
        "description": _get_guide("random-index"),
        "sections": [
            {
                "title": "Random Number Generation (Numpy-Like :class:`~numpy.random.Generator`).",
                "description": (
                    # _get_submodule("scikitplot.random", "_kiss.kiss_random")
                    # + "\n\n" +
                    _get_guide("random-index")
                ),
                "autosummary": [
                    'Kiss32Random',
                    'Kiss64Random',
                    'KissRandom',
                    'KissSeedSequence',
                    'KissBitGenerator',
                    'KissGenerator',
                    'KissRandomState',
                    'default_rng',
                    'kiss_context',
                ],
                # for inheritance-diagram
                "classes": [
                    "Kiss32Random",
                    "Kiss64Random",
                    "KissSeedSequence",
                    "KissBitGenerator",
                    "KissGenerator",
                    "KissRandomState",
                ],
            },
            {
                "title": "``KissGenerator`` Distribution Methods",
                "description": (
                    # _get_submodule("scikitplot.random", "__init__")
                    # + "\n\n" +
                    _get_guide("random-index")
                ),
                "autosummary": [
                    # KissGenerator Distribution Methods
                    'choice',
                    'integers',
                    'normal',
                    'permutation',
                    'random',
                    'shuffle',
                    'uniform',
                ],
            },
        ],
    },
    "scikitplot.rank_bm25": {
        "short_summary": "Lexical document ranking with seven BM25 recipes.",
        "description": _get_guide("rank_bm25-index"),
        "sections": [
            {
                "title": "Identities for a lexical build",
                "description": None,
                "autosummary": [
                    "RECIPES",
                    "Analyzer",
                    "Recipe",
                    "lexical_identity",
                ],
            },
            {
                "title": "BM25 Variations",
                "description": None,
                "autosummary": [
                    "BM25",
                    "BM25Okapi",
                    "BM25L",
                    "BM25Plus",
                    "BM25Adpt",
                    "BM25T",
                    "BM25Atire",
                    "BM25Lucene",
                    "BM25NonNegIdf",
                    "BM25SmoothIdf",
                ],
            },
            {
                "title": "Score calibration",
                "description": None,
                "autosummary": [
                    "CALIBRATION_METHODS",
                    "ScoreCalibrator",
                ],
            },
            {
                "title": "Validation",
                "description": None,
                "autosummary": [
                    "require_count",
                    "require_index",
                ],
            },
        ],
    },
    "scikitplot.seaborn": {
        "short_summary": "Extended Seaborn",
        "description": _get_guide("seaborn-index"),
        "sections": [
            {
                "title": ".api into .seaborn",
                # "description": None,
                # "description": (
                #     _get_submodule("scikitplot.seaborn", "_auc")
                #     + "\n\n" +
                #     _get_guide("auc-index")
                # ),
                "description": _get_guide("aucplot-index", "evalplot-index"),
                "autosummary": [
                    "aucplot",
                    "evalplot",
                    "modelplot",
                ],
            },
            {
                "title": ".decile.kds into .seaborn",
                "description": (
                    _get_submodule("scikitplot.seaborn", "_decile")
                    + "\n\n" +
                    _get_guide("decileplot-index")
                ),
                "autosummary": [
                    "decileplot",
                    "print_labels",
                ],
            },
        ],
    },
    "scikitplot.stats": {
        "short_summary": "Statistical tools for data visualization and interpretation.",
        "description": _get_guide("stats-index"),
        "sections": [
            {
                "title": "Model Comparison",
                "description": (
                    _get_submodule("scikitplot.stats", "_model_comparison")
                    + "\n\n" +
                    _get_guide("stats-model-comparison")
                ),
                "autosummary": [
                    "cochran_q_test",
                    "delong_test",
                    "mcnemar_test",
                ],
            },
            {
                "title": "Model Comparison over Many Data Sets",
                "description": (
                    _get_submodule("scikitplot.stats", "_many_datasets")
                    + "\n\n" +
                    _get_guide("stats-many-datasets")
                ),
                "autosummary": [
                    "friedman_posthoc_test",
                ],
            },
            {
                "title": "Uncertainty of a Score",
                "description": (
                    _get_submodule("scikitplot.stats", "_bootstrap_interval")
                    + "\n\n" +
                    _get_guide("stats-bootstrap-interval")
                ),
                "autosummary": [
                    "bootstrap_interval",
                ],
            },
            {
                "title": "Astrostatistics: Bayesian Blocks for Time Series Analysis",
                "description": (
                    # _get_submodule("scikitplot.cexternals", "_astropy")
                    # + "\n\n" +
                    _get_guide("astrostatistics-index")
                ),
                "autosummary": [
                    "Events",
                    "FitnessFunc",
                    "PointMeasures",
                    "RegularEvents",
                    "bayesian_blocks",
                ],
            },
            {
                "title": "Astrostatistics Tools",
                "description": (
                    _get_submodule("scikitplot.cexternals._astropy.stats", "funcs", document_in="scikitplot.stats")
                    + "\n\n" +
                    _get_guide("astrostatistics-index")
                ),
                "autosummary": [
                    "binned_binom_proportion",
                    "binom_conf_interval",
                    "bootstrap",
                    "cdf_from_intervals",
                    "fold_intervals",
                    "gaussian_fwhm_to_sigma",
                    "gaussian_sigma_to_fwhm",
                    "histogram_intervals",
                    "interval_overlap_length",
                    "kuiper",
                    "kuiper_false_positive_probability",
                    "kuiper_two",
                    "mad_std",
                    "median_absolute_deviation",
                    "poisson_conf_interval",
                    "signal_to_noise_oir_ccd",
                ],
            },
            {
                "title": "Astrostatistics: Selecting the bin width of histograms",
                # "description": (
                #     _get_submodule("scikitplot.cexternals._astropy.stats", "histogram")
                #     + "\n\n" +
                #     _get_guide("astrostatistics-index")
                # ),
                "autosummary": [
                    "calculate_bin_edges",
                    "freedman_bin_width",
                    "histogram",
                    "knuth_bin_width",
                    "scott_bin_width",
                ],
            },
            {
                "title": "Astrostatistics: Model Selection",
                "description": (
                    _get_submodule("scikitplot.cexternals._astropy.stats", "info_theory", document_in="scikitplot.stats")
                    + "\n\n" +
                    _get_guide("astrostatistics-index")
                ),
                "autosummary": [
                    "akaike_info_criterion",
                    "akaike_info_criterion_lsq",
                    "bayesian_info_criterion",
                    "bayesian_info_criterion_lsq",
                ],
            },
            {
                "title": "Astrostatistics: Robust Biweight Estimators",
                "description": (
                    _get_submodule("scikitplot.cexternals._astropy.stats", "biweight", document_in="scikitplot.stats")
                    + "\n\n" +
                    _get_guide("astrostatistics-index")
                ),
                "autosummary": [
                    "biweight_location",
                    "biweight_midcorrelation",
                    "biweight_midcovariance",
                    "biweight_midvariance",
                    "biweight_scale",
                ],
            },
            {
                "title": "Astrostatistics: Sigma Clipping",
                "description": (
                    _get_submodule("scikitplot.cexternals._astropy.stats", "sigma_clipping", document_in="scikitplot.stats")
                    + "\n\n" +
                    _get_guide("astrostatistics-index")
                ),
                "autosummary": [
                    "SigmaClip",
                    "SigmaClippedStats",
                    "sigma_clip",
                    "sigma_clipped_stats",
                ],
            },
            {
                "title": "Astrostatistics: Circular Statistics",
                "description": (
                    _get_submodule("scikitplot.cexternals._astropy.stats", "circstats", document_in="scikitplot.stats")
                    + "\n\n" +
                    _get_guide("astrostatistics-index")
                ),
                "autosummary": [
                    "circcorrcoef",
                    "circmean",
                    "circmoment",
                    "circstd",
                    "circvar",
                    "rayleightest",
                    "vonmisesmle",
                    "vtest",
                ],
            },
            {
                "title": "Astrostatistics: Jackknife Resampling",
                "description": (
                    _get_submodule("scikitplot.cexternals._astropy.stats", "jackknife", document_in="scikitplot.stats")
                    + "\n\n" +
                    _get_guide("astrostatistics-index")
                ),
                "autosummary": [
                    "jackknife_resampling",
                    "jackknife_stats",
                ],
            },
            {
                "title": "Astrostatistics: Spatial Statistics",
                "description": (
                    _get_submodule("scikitplot.cexternals._astropy.stats", "spatial", document_in="scikitplot.stats")
                    + "\n\n" +
                    _get_guide("astrostatistics-index")
                ),
                "autosummary": [
                    "RipleysKEstimator",
                ],
            },
            {
                "title": "Discrete Distributions Tools",
                "description": (
                    _get_submodule("scikitplot.externals._tweedie", "_tweedie_dist", document_in="scikitplot.stats")
                    + "\n\n" +
                    _get_guide("tweedie-dist-index")
                ),
                "autosummary": [
                    "tweedie_gen",
                    "tweedie",
                ],
            },
        ],
    },
    "scikitplot.utils": {
      "short_summary": "Development Utilities",
      "description": (
        _get_guide("developers-guide-index", is_developer=True)
      ),
      "sections": [
        {
          "title": "Time Utilities",
          "description": _get_submodule("scikitplot.utils", "_time"),
          "autosummary": [
            '_time.Timer',
          ],
        },
        {
          "title": "Path Utilities",
          "description": _get_submodule("scikitplot.utils", "_path"),
          "autosummary": [
            '_path.PathNamer',
            '_path.get_path',
            '_path.make_path',
            '_path.remove_path',
          ],
        },
        # {
        #   "title": "Optimal matplotlib operations",
        #   "description": _get_submodule("scikitplot.utils", "_figures"),
        #   "autosummary": [
        #     '_figures.save_figure',
        #   ],
        # },
        # {
        #   "title": "Optimal mathematical operations",
        #   "description": _get_submodule("scikitplot.utils", "_helpers"),
        #   "autosummary": [
        #     '_helpers.validate_labels',
        #     '_helpers.cumulative_gain_curve',
        #     '_helpers.binary_ks_curve',
        #   ],
        # },
        # {
        #   "title": "Input and parameter validation",
        #   "description": _get_submodule("scikitplot.utils", "validation"),
        #   "autosummary": [
        #     'validation.validate_plotting_kwargs',
        #   ],
        # },
      ],
    },
    # "scikitplot.utils": {
    #   "short_summary": "Development Utilities",
    #   "description": (
    #     _get_guide("developers-guide-index", is_developer=True)
    #   ),
    #   "sections": [
    #     {
    #       "title": "Optimal matplotlib operations",
    #       "description": _get_submodule("scikitplot.utils", "_figures"),
    #       "autosummary": [
    #         '_figures.save_figure',
    #       ],
    #     },
    #     {
    #       "title": "Optimal mathematical operations",
    #       "description": _get_submodule("scikitplot.utils", "_helpers"),
    #       "autosummary": [
    #         '_helpers.validate_labels',
    #         '_helpers.cumulative_gain_curve',
    #         '_helpers.binary_ks_curve',
    #       ],
    #     },
    #     {
    #       "title": "Input and parameter validation",
    #       "description": _get_submodule("scikitplot.utils", "validation"),
    #       "autosummary": [
    #         'validation.validate_plotting_kwargs',
    #       ],
    #     },
    #   ],
    # },
    "scikitplot.visualkeras": {
        "short_summary": (
            "Architecture diagrams of Keras models "
            "(standalone Keras or the one in TensorFlow)."
        ),
        "description": _get_guide("visualkeras-index"),
        "sections": [
            {
                "title": "Views",
                "description": None,
                "autosummary": [
                    "layered_view",
                    "graph_view",
                    "functional_view",
                    "lenet_view",
                    "show",
                ],
            },
            {
                "title": "Options",
                "description": None,
                "autosummary": [
                    "LayeredOptions",
                    "GraphOptions",
                    "FunctionalOptions",
                    "LenetOptions",
                ],
            },
            {
                "title": "Presets",
                "description": None,
                "autosummary": [
                    "LAYERED_PRESETS",
                    "GRAPH_PRESETS",
                    "FUNCTIONAL_PRESETS",
                    "LENET_PRESETS",
                    "LAYERED_TEXT_CALLABLES",
                ],
            },
            {
                "title": "Visualization Helper",
                "description": None,
                "autosummary": [
                    "SpacingDummyLayer",
                ],
            },
        ],
    },
}


"""
CONFIGURING DEPRECATED_APIS_REFERENCE
====================================

DEPRECATED_APIS_REFERENCE: dict[str, list[str]]

DEPRECATED_APIS_REFERENCE maps each deprecation target version to a corresponding
autosummary block. It will be placed at the bottom of the APIs index page under the
"Recently deprecated" section. Essentially, the rendered section would look like the
following:

|------------------------------------------|
|     To be removed in {{ version_1 }}     |
|     --------------------------------     |
|     {{ autosummary_1 }}                  |
|                                          |
|     To be removed in {{ version_2 }}     |
|     --------------------------------     |
|     {{ autosummary_2 }}                  |
|                                          |
|     More versions...                     |
|------------------------------------------|

Note that the autosummary here assumes that the current module is `scikitplot`, i.e., if
`scikitplot.utils.Memory` is deprecated, one should put `utils.Memory` in the "entries"
slot of the autosummary block.

Example:

DEPRECATED_APIS_REFERENCE = {
    "0.24": [
        "api.estimators.plot_learning_curve",
        "utils.show_versions",
    ],
}
"""

DEPRECATED_APIS_REFERENCE: dict[str, list[str]] = {
    "0.5": [
        "_factory_api",  # Visualizations (object-based, explicit)
        "api.metrics.plot_roc_curve",
        "api.metrics.plot_precision_recall_curve",
    ]
}  # type: ignore
