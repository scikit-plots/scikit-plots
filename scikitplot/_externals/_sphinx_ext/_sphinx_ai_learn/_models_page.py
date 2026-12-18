# scikitplot/_externals/_sphinx_ext/_sphinx_ai_learn/_models_page.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The ``ai-learn-models`` directive: a site's models and endpoints, on a page.

At build time the page lists what the configuration says: the runtime, the
proxy, the models and whether stub (test) models are offered. In the browser,
``_static/models-page.js`` adds the proxy's live generation catalog: each
modality's state, its backends (live or test) and the reason it is or is not
available. The build makes no network call.

Notes
-----
**User note.** Put the directive on any page::

    .. ai-learn-models::

**Developer note.** :func:`configuration_rows` is pure and Sphinx-free; the
directive only turns its rows into a docutils table. Values come from public
configuration only (the same values are already serialised into every page).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from docutils import nodes
from sphinx.util.docutils import SphinxDirective

__all__ = ["LIVE_MARKER", "ModelsDirective", "configuration_rows"]

#: Attribute of the element ``models-page.js`` fills with the live catalog.
LIVE_MARKER = "data-learn-models-live"
_MAX_LISTED = 32
_STUBS_ON = "offered (test backends: no provider call)"
_STUBS_OFF = "not offered"
_KEYS = "held by the proxy; this site holds none"


def _model_name(row: Any) -> str:
    """Return a display name for an assistant model entry (dict or string)."""
    if isinstance(row, str):
        return row.strip()
    if isinstance(row, Mapping):
        for key in ("label", "model", "id"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _names(values: Iterable[Any]) -> str:
    """Join display names; cap the list so one page stays readable."""
    names = [name for name in (_model_name(v) for v in values) if name]
    if not names:
        return ""
    shown = ", ".join(names[:_MAX_LISTED])
    extra = len(names) - _MAX_LISTED
    return f"{shown} (and {extra} more)" if extra > 0 else shown


def configuration_rows(
    *,
    runtime: str,
    endpoint: Mapping[str, Any] | None = None,
    assistant_models: Any = None,
    assistant_profiles: Any = None,
    assistant_stub_models: Any = True,
) -> list[tuple[str, str]]:
    """
    Describe a site's AI configuration as ``(label, value)`` rows.

    Parameters
    ----------
    runtime : {"none", "assistant", "endpoint"}
        ``ai_learn_runtime``.
    endpoint : mapping, optional
        The normalised ``ai_learn_endpoint`` (``base``, ``models``,
        ``stub_models``); used with ``runtime = "endpoint"``.
    assistant_models, assistant_profiles, assistant_stub_models : optional
        ``ai_assistant_panel_api_models``, ``ai_assistant_endpoint_profiles``
        and ``ai_assistant_panel_stub_models``; used with
        ``runtime = "assistant"``.

    Returns
    -------
    list of tuple of str
        Rows in a fixed order; identical configuration gives identical rows.

    Examples
    --------
    >>> configuration_rows(runtime="none")[0]
    ('Runtime', 'none: this site makes no AI requests')
    """
    if runtime == "endpoint":
        endpoint = endpoint or {}
        models = list(endpoint.get("models") or [])
        stubs = _STUBS_ON
        if not endpoint.get("stub_models", True):
            stubs = _STUBS_OFF
        return [
            ("Runtime", "endpoint: the Learn studios use one AI proxy"),
            ("Proxy", str(endpoint.get("base") or "")),
            ("Models", _names(models) or "the text models the proxy advertises"),
            ("Stub models", stubs),
            ("Keys", _KEYS),
        ]
    if runtime == "assistant":
        profiles = {}
        if isinstance(assistant_profiles, Mapping):
            profiles = assistant_profiles
        labels = []
        for key in sorted(profiles, key=str):
            value = profiles[key]
            label = value.get("label") if isinstance(value, Mapping) else None
            if not (isinstance(label, str) and label.strip()):
                label = str(key)
            labels.append(label.strip())
        models: list[Any] = []
        if isinstance(assistant_models, (list, tuple)):
            models = list(assistant_models)
        elif isinstance(assistant_models, str) and assistant_models:
            models = [assistant_models]
        stubs = _STUBS_ON
        if assistant_stub_models is False:
            stubs = _STUBS_OFF
        return [
            ("Runtime", "assistant: the AI Assistant chooses the model and endpoint"),
            ("Endpoint profiles", ", ".join(labels) or "none configured"),
            ("Models", _names(models) or "none listed"),
            ("Stub models", stubs),
            ("Keys", _KEYS),
        ]
    return [("Runtime", "none: this site makes no AI requests")]


def _table(rows: Sequence[tuple[str, str]]) -> nodes.table:
    """Build a two-column docutils table from ``rows``."""
    table = nodes.table(classes=["learn-models-config"])
    group = nodes.tgroup(cols=2)
    table += group
    group += nodes.colspec(colwidth=30)
    group += nodes.colspec(colwidth=70)
    head = nodes.thead()
    group += head
    header = nodes.row()
    for title in ("Setting", "Value"):
        header += nodes.entry("", nodes.paragraph(text=title))
    head += header
    body = nodes.tbody()
    group += body
    for label, value in rows:
        line = nodes.row()
        line += nodes.entry("", nodes.paragraph(text=label))
        line += nodes.entry("", nodes.paragraph(text=value))
        body += line
    return table


class ModelsDirective(SphinxDirective):
    """Render the configured models and endpoints, plus a live-catalog slot."""

    has_content = False

    def run(self) -> list[nodes.Node]:
        """Return the configuration table and, with a runtime, the live slot."""
        config = self.config
        runtime = config.ai_learn_runtime
        rows = configuration_rows(
            runtime=runtime,
            endpoint=getattr(self.env.app, "_ai_learn_endpoint", None),
            assistant_models=getattr(config, "ai_assistant_panel_api_models", None),
            assistant_profiles=getattr(config, "ai_assistant_endpoint_profiles", None),
            assistant_stub_models=getattr(
                config, "ai_assistant_panel_stub_models", True
            ),
        )
        result: list[nodes.Node] = [_table(rows)]
        if runtime != "none":
            result.append(
                nodes.raw(
                    "",
                    f'<div class="learn-models-live" {LIVE_MARKER}="" aria-live="polite">'
                    "<p>The live catalog appears here when the proxy answers "
                    "(it needs JavaScript).</p></div>",
                    format="html",
                )
            )
        return result
