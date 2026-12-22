# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
One machine-readable account of which backend serves each generation modality.

The proxy already publishes a capability document per feature (chat routing,
``provider_artifact_output`` image/audio generators, ``video_generation``,
``audio_generation``, ``document_generation``), each with its own shape. Every
browser studio (Assistant panel, AI Learn whiteboard/audio/video/document)
re-derives "is this available, and who renders it?" from a different part of
that payload. This module projects those documents into one catalog, so a
reader asks one question per modality and gets one answer.

The catalog is a *view*: it is computed only from the capability document the
proxy already returns, plus the text backends the router resolves. It adds no
authority, no URL and no credential, and it never guesses a provider from a
model name.

Contract ``scikitplot-generation-catalog-v1``::

    {
      "contract": "scikitplot-generation-catalog-v1",
      "modalities": [
        {
          "modality": "text" | "document" | "image" | "audio" | "video" | "whiteboard",
          "state": "live" | "test" | "unavailable",
          "preferred": <backend id> | null,
          "backends": [{"id": str, "provider": str, "model": str | null,
                        "execution": "live" | "test"}, ...],
          "depends_on": <modality> | null,
          "endpoint": <proxy route> | null,
          "reason": str
        }, ...
      ],
      "text_choice": {
        "default": <model or "model@provider"> | null, "fallback": bool,
        "providers": [{"id": str, "name": str,
                       "state": "ready" | "refused" | "not-configured",
                       "reason": str | null,
                       "models": [{"id": str, "reason"?: str}, ...]}, ...]
      }
    }

``modalities`` says what answers now; ``text_choice``, added by the server, says
which providers the site has, so that one without credit is shown with its
reason instead of missing.

``state`` is ``live`` when at least one non-test backend serves the modality,
``test`` when only deterministic test backends (``stub/...`` models, diagnostic
renderers, the stub video backend) do, and ``unavailable`` otherwise. Backends
are ordered live before test, then by the site's provider order, then by id,
and ``preferred`` is the first; the
AI Learn whiteboard studio already chooses its renderer by that rule.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

#: The contract identifier published with the catalog.
GENERATION_CATALOG_CONTRACT = "scikitplot-generation-catalog-v1"

#: Modalities in the order they are published.
MODALITIES = ("text", "document", "image", "audio", "video", "whiteboard")

#: Upper bound on backends listed per modality (the capability documents are
#: bounded too; this keeps the catalog small whatever an operator configures).
MAX_BACKENDS = 64

#: Video backend modes that render (``stub`` is the deterministic test backend).
VIDEO_MODES = ("stub", "upstream")


def _route(endpoint: Any) -> str | None:
    """Return ``endpoint`` when it is a proxy route (``/...``), else ``None``."""
    if isinstance(endpoint, str) and endpoint.startswith("/"):
        return endpoint
    return None


def _backend(
    backend_id: Any, provider: Any, model: Any, *, test: bool
) -> dict[str, Any] | None:
    """Return one public backend row, or ``None`` when its id is unusable."""
    if not isinstance(backend_id, str) or not backend_id.strip():
        return None
    name = str(provider).strip()[:64] if provider else ""
    model_id = model.strip()[:200] if isinstance(model, str) else ""
    return {
        "id": backend_id.strip()[:200],
        "provider": name or "unknown",
        "model": model_id or None,
        "execution": "test" if test else "live",
    }


def _ordered(
    rows: Iterable[tuple[dict[str, Any] | None, int]],
) -> list[dict[str, Any]]:
    """
    Order rows live before test, then by rank, within the list bound.

    Rows of one rank keep the order they were given in.

    Empty rows and repeated ids are dropped (the first row of an id wins).
    When there are more than :data:`MAX_BACKENDS`, every rank keeps an equal
    share first, so one provider's long list never hides the next provider or
    the test backends.
    """
    seen: dict[str, tuple[dict[str, Any], int]] = {}
    for row, rank in rows:
        if row is not None and row["id"] not in seen:
            seen[row["id"]] = (row, rank)
    ordered = sorted(seen.values(), key=lambda r: (r[0]["execution"] != "live", r[1]))
    if len(ordered) > MAX_BACKENDS:
        place: dict[int, int] = {}
        turns = []
        for position, (_row, rank) in enumerate(ordered):
            place[rank] = place.get(rank, -1) + 1
            turns.append((place[rank], position))
        kept = sorted(position for _turn, position in sorted(turns)[:MAX_BACKENDS])
        ordered = [ordered[position] for position in kept]
    return [row for row, _rank in ordered]


def _rank(row: Mapping[str, Any]) -> int:
    """Return a row's place in the site's provider order (first when unset)."""
    rank = row.get("rank", 0)
    return rank if isinstance(rank, int) and not isinstance(rank, bool) else 0


def _entry(
    modality: str,
    backends: Sequence[dict[str, Any]],
    *,
    enabled: bool,
    endpoint: Any,
    reason: str,
    depends_on: str | None = None,
) -> dict[str, Any]:
    """Return one modality row; ``state`` follows from ``enabled`` and backends."""
    if not enabled or not backends:
        state = "unavailable"
    elif any(b["execution"] == "live" for b in backends):
        state = "live"
    else:
        state = "test"
    return {
        "modality": modality,
        "state": state,
        "preferred": backends[0]["id"] if state != "unavailable" else None,
        "backends": list(backends) if state != "unavailable" else [],
        "depends_on": depends_on,
        "endpoint": _route(endpoint),
        "reason": reason,
    }


def _derived(
    modality: str, base: Mapping[str, Any], *, endpoint: Any, enabled: bool, reason: str
) -> dict[str, Any]:
    """Return a modality rendered by another one (it inherits that one's backends)."""
    if not enabled:
        why = "disabled-by-operator"
    elif base["state"] == "unavailable":
        why = f"{base['modality']}-unavailable"
    else:
        why = reason
    usable = enabled and base["state"] != "unavailable"
    return {
        "modality": modality,
        "state": base["state"] if usable else "unavailable",
        "preferred": base["preferred"] if usable else None,
        "backends": list(base["backends"]) if usable else [],
        "depends_on": base["modality"],
        "endpoint": _route(endpoint),
        "reason": why,
    }


def build_generation_catalog(
    capabilities: Mapping[str, Any], text_backends: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """
    Project the proxy's capability document into one generation catalog.

    Parameters
    ----------
    capabilities : mapping
        The proxy's public capability document (``_public_capabilities()``
        without the catalog itself). Missing or malformed sections count as
        unavailable; nothing raises.
    text_backends : sequence of mapping
        The chat models the router serves, each ``{"id", "provider", "test",
        "ready", "rank"}``: ``provider`` is the adapter the router resolves for that
        model (never inferred from its name here), ``test`` marks
        deterministic ``stub/...`` models, and ``ready: False`` (a path missing
        its credential) leaves the row out. A row without ``ready`` counts as
        ready. ``rank`` is the provider's place in the calling site's order.
        ``why`` says why a row is not ready; with no live row left, it is the
        modality's ``reason``.

    Returns
    -------
    dict
        The ``scikitplot-generation-catalog-v1`` document described in the
        module docstring; equal inputs give equal output.

    Notes
    -----
    **User notes.** Read ``modalities[i].state`` to decide whether a studio can
    run, ``preferred`` for the backend it will use and ``reason`` for what to
    tell the reader when it cannot. ``test`` means it runs, but only with a
    deterministic test backend: results show the workflow, not model quality.

    **Developer notes.** Only fields already public in the capability document
    are copied, each bounded. A new modality is added to ``MODALITIES`` and
    built here from its own capability section, so every reader picks it up.
    """
    caps = capabilities if isinstance(capabilities, Mapping) else {}

    rows = [
        row
        for row in text_backends
        if isinstance(row, Mapping)
        and isinstance(row.get("id"), str)
        and row["id"].strip()
    ]
    text_rows = _ordered(
        (
            _backend(
                row.get("id"),
                row.get("provider"),
                row.get("id"),
                test=row.get("test") is True,
            ),
            _rank(row),
        )
        for row in rows
        if row.get("ready", True) is not False
    )
    held_back = next(
        (r["why"] for r in rows if r.get("ready") is False and r.get("why")), None
    )
    if held_back and not any(row["execution"] == "live" for row in text_rows):
        # Why there is no real model, even when the test ones answer.
        text_reason = str(held_back)[:64]
    elif text_rows:
        text_reason = "routed-models"
    elif rows:
        text_reason = "routes-not-ready"
    else:
        text_reason = "no-routed-models"
    text = _entry(
        "text",
        text_rows,
        enabled=True,
        endpoint="/v1/chat/completions",
        reason=text_reason,
    )

    artifact = caps.get("provider_artifact_output")
    artifact = artifact if isinstance(artifact, Mapping) else {}
    generators = artifact.get("generators")
    generators = (
        [g for g in generators if isinstance(g, Mapping)]
        if isinstance(generators, list)
        else []
    )

    def generator_rows(kind: str) -> list[dict[str, Any]]:
        return _ordered(
            (
                _backend(
                    g.get("id"),
                    g.get("provider"),
                    g.get("model"),
                    test=g.get("diagnostic") is True,
                ),
                0,
            )
            for g in sorted(generators, key=lambda g: str(g.get("id")))
            if g.get("kind") == kind
        )

    image_rows = generator_rows("image")
    image = _entry(
        "image",
        image_rows,
        enabled=bool(image_rows),
        endpoint=artifact.get("endpoint"),
        reason="renderer-configured" if image_rows else "no-image-renderer",
    )

    audio_cap = caps.get("audio_generation")
    audio_cap = audio_cap if isinstance(audio_cap, Mapping) else {}
    audio = _entry(
        "audio",
        generator_rows("audio"),
        enabled=audio_cap.get("enabled") is True,
        endpoint=audio_cap.get("endpoint"),
        reason=str(audio_cap.get("reason") or "no-audio-renderer")[:64],
    )

    video_cap = caps.get("video_generation")
    video_cap = video_cap if isinstance(video_cap, Mapping) else {}
    video_mode = video_cap.get("mode")
    video_enabled = video_cap.get("enabled") is True and video_mode in VIDEO_MODES
    video_rows: list[dict[str, Any]] = []
    if video_enabled:
        stub = video_mode == "stub"
        video_rows = _ordered(
            [(_backend(f"video/{video_mode}", video_mode, None, test=stub), 0)]
        )
    video = _entry(
        "video",
        video_rows,
        enabled=video_enabled,
        endpoint=video_cap.get("endpoint"),
        reason=str(video_cap.get("reason") or "disabled-by-operator")[:64],
    )

    document_cap = caps.get("document_generation")
    document_cap = document_cap if isinstance(document_cap, Mapping) else {}
    document = _derived(
        "document",
        text,
        endpoint=document_cap.get("endpoint"),
        enabled=document_cap.get("enabled") is True,
        reason="chat-backed",
    )
    whiteboard = _derived(
        "whiteboard",
        image,
        endpoint=artifact.get("endpoint"),
        enabled=True,
        reason="rendered-by-image-backend",
    )

    by_name = {
        "text": text,
        "document": document,
        "image": image,
        "audio": audio,
        "video": video,
        "whiteboard": whiteboard,
    }
    return {
        "contract": GENERATION_CATALOG_CONTRACT,
        "modalities": [by_name[name] for name in MODALITIES],
    }
