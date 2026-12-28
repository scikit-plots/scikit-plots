# scikitplot/corpus/_sections.py
#
# flake8: noqa: D213
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
The sections of a document: its table of contents, with the pieces of each part.

Notes
-----
**User-focused.**

.. code-block:: python

    from scikitplot.corpus import derive_sections

    for section in derive_sections(documents):
        print("  " * len(section.path), section.title, len(section.positions))

**Developer-focused.**  This is the one place that says where a section begins
and ends. :func:`~scikitplot.corpus.derive_graph` makes its ``heading`` nodes
from it and :class:`~scikitplot.corpus.SectionRetriever` walks through it, so the
two cannot disagree. Like the graph, sections are derived from stored fields
and never stored themselves.

A title is not an identity: a chapter may have two parts called "Notes".
``StructureChunker`` therefore records where each heading of a piece begins
(``metadata["heading_starts"]``). Pieces without that field, such as those of
``OfficeReader``, are told apart by their order: a path that was left and comes
back is a new section. Only two *neighbouring* sections with the same titles
all the way down cannot be told apart then, and stay one.

See Also
--------
scikitplot.corpus._graph : the same outline as nodes and edges.
scikitplot.corpus._hierarchy : validation and traversal, which take sections too.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Iterable

from ._hierarchy import DEFAULT_MAX_DEPTH

__all__: list[str] = [
    "Section",
    "derive_sections",
]


@dataclasses.dataclass(frozen=True)
class Section:
    """One part of a document: a heading and the pieces directly under it.

    Parameters
    ----------
    doc_id : str
        Its identity, which is also its ``node_id`` in
        :func:`~scikitplot.corpus.derive_graph`.
    parent_doc_id : str or None
        The section it is a part of; ``None`` for a whole source.
    title : str
        The heading's text, or the ``input_path`` of a whole source.
    path : tuple of str, optional
        The titles from the outermost heading down to this one. ``()`` for a
        whole source.
    level : int or None, optional
        The heading level that the markup gives (3 for ``###``), when a piece
        of its own records it. ``len(path)`` is its depth in the tree; the two
        differ when a document leaves out levels.
    positions : tuple of int, optional
        Its own pieces, as positions in the documents that were given, in
        document order. Pieces of its sub-sections are not among them.

    Notes
    -----
    **Developer.**  The names ``doc_id`` and ``parent_doc_id`` are those of
    :class:`~scikitplot.corpus.CorpusDocument`, so
    :func:`~scikitplot.corpus.validate_hierarchy`,
    :func:`~scikitplot.corpus.children`, :func:`~scikitplot.corpus.descendants`
    and :func:`~scikitplot.corpus.ancestors` take sections as they are. The tree
    is a flat tuple and not a nested object, so no depth can exhaust the stack.
    """

    doc_id: str
    parent_doc_id: str | None
    title: str
    path: tuple[str, ...] = ()
    level: int | None = None
    positions: tuple[int, ...] = ()


def _source_node_id(doc: Any) -> str:
    """Return the node id for a document's physical origin."""
    source_type = getattr(getattr(doc, "source_type", None), "value", "unknown")
    return f"source:{source_type}:{getattr(doc, 'input_path', '')}"


def _metadata(doc: Any) -> dict[str, Any]:
    """Return a document's metadata, or an empty mapping when it has none."""
    metadata = getattr(doc, "metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _heading_path(doc: Any) -> tuple[str, ...]:
    """Return a document's heading path, or ``()`` when it has none.

    Parameters
    ----------
    doc : object
        A document; ``metadata["heading_path"]`` is read when ``metadata`` is
        a mapping.

    Returns
    -------
    tuple of str
        The titles from the outermost heading inwards, as ``StructureChunker``
        records them. Anything but a list or tuple of non-empty strings is
        not a heading path and gives ``()``.
    """
    path = _metadata(doc).get("heading_path")
    if not isinstance(path, (list, tuple)) or not path:
        return ()
    if not all(isinstance(title, str) and title for title in path):
        return ()
    return tuple(path)


def _heading_starts(doc: Any, depth: int) -> tuple[int | None, ...]:
    """Return where each of ``depth`` headings begins, ``None`` when unknown.

    The recorded places count only as a whole: one place for each title, each a
    plain ``int``. Anything else says nothing about which section this is.
    """
    starts = _metadata(doc).get("heading_starts")
    if (
        isinstance(starts, (list, tuple))
        and len(starts) == depth
        and all(isinstance(at, int) and not isinstance(at, bool) for at in starts)
    ):
        return tuple(starts)
    return (None,) * depth


def _heading_level(doc: Any) -> int | None:
    """Return the level that the markup gives a document's innermost heading."""
    metadata = _metadata(doc)
    for key in ("section_level", "heading_level"):
        level = metadata.get(key)
        if isinstance(level, int) and not isinstance(level, bool):
            return level
    return None


def _heading_node_id(source_id: str, path: tuple[str, ...], nth: int) -> str:
    """Return the id of the ``nth`` section with ``path`` (JSON: no clash)."""
    name = f"heading:{source_id}:{json.dumps(list(path), ensure_ascii=True)}"
    return name if nth == 1 else f"{name}:{nth}"


def _order_key(doc: Any) -> tuple[int, int, int]:
    """Return a sequential ordering key from the index fields."""
    return (
        getattr(doc, "chunk_index", 0) or 0,
        getattr(doc, "paragraph_index", 0) or 0,
        getattr(doc, "frame_index", 0) or 0,
    )


def derive_sections(documents: Iterable[Any]) -> tuple[Section, ...]:
    r"""Return the sections of ``documents``, each source in document order.

    Parameters
    ----------
    documents : iterable of CorpusDocument
        Pieces with ``metadata["heading_path"]``, as ``StructureChunker`` and
        ``OfficeReader`` record it. A piece without one belongs to its source
        as a whole.

    Returns
    -------
    tuple of Section
        For each source (``input_path`` and ``source_type``), in order of first
        appearance: the whole source, then its sections as they stand in the
        document, so a section comes after the one that it is a part of.

    See Also
    --------
    derive_graph : The same outline as nodes and edges.
    SectionRetriever : Finds an answer by walking through it.

    Notes
    -----
    **User.**  Every piece stands in exactly one section: the innermost one
    that it lies in. Text before the first heading belongs to the whole source.
    Levels may jump or begin with 3: a section is a part of the section that is
    open above it, whatever the numbers are.

    **Developer.**  Linear in the number of pieces. A path deeper than
    ``DEFAULT_MAX_DEPTH`` of the hierarchy module (64) is cut there and its
    pieces stay in the last section above the cut, so
    :func:`~scikitplot.corpus.validate_hierarchy` accepts every result.

    Examples
    --------
    >>> from scikitplot.corpus import CorpusDocument, StructureChunker
    >>> text = "# Guide\n\nIntro.\n\n## Install\n\nUse pip.\n\n## Use\n\nCall it.\n"
    >>> chunks = StructureChunker().chunk(text).chunks
    >>> docs = [
    ...     CorpusDocument.create("guide.md", i, c.text, metadata=dict(c.metadata))
    ...     for i, c in enumerate(chunks)
    ... ]
    >>> for section in derive_sections(docs):
    ...     print(len(section.path), section.title, section.positions)
    0 guide.md ()
    1 Guide (0,)
    2 Install (1,)
    2 Use (2,)
    """
    by_source: dict[str, list[tuple[int, Any]]] = {}
    for position, doc in enumerate(documents):
        by_source.setdefault(_source_node_id(doc), []).append((position, doc))

    sections: list[Section] = []
    own: list[list[int]] = []  # the pieces of sections[i]
    levels: list[int | None] = []
    for source_id, pieces in by_source.items():
        pieces.sort(key=lambda piece: _order_key(piece[1]))
        title = str(getattr(pieces[0][1], "input_path", ""))
        seen: dict[tuple[str, ...], int] = {}  # how often a path has begun
        # The section that is open at each depth, and what tells it apart.
        open_at = [len(sections)]
        open_keys: list[tuple[str, int | None]] = []
        sections.append(Section(doc_id=source_id, parent_doc_id=None, title=title))
        own.append([])
        levels.append(None)
        for position, doc in pieces:
            path = _heading_path(doc)
            keys = list(zip(path, _heading_starts(doc, len(path))))[:DEFAULT_MAX_DEPTH]
            depth = 0
            for held, key in zip(open_keys, keys):
                if held != key:
                    break
                depth += 1
            del open_at[depth + 1 :], open_keys[depth:]
            for upto in range(depth + 1, len(keys) + 1):
                part = path[:upto]
                seen[part] = seen.get(part, 0) + 1
                parent = sections[open_at[-1]]
                open_at.append(len(sections))
                open_keys.append(keys[upto - 1])
                sections.append(
                    Section(
                        doc_id=_heading_node_id(source_id, part, seen[part]),
                        parent_doc_id=parent.doc_id,
                        title=part[-1],
                        path=part,
                    )
                )
                own.append([])
                levels.append(None)
            here = open_at[-1]
            own[here].append(position)
            if levels[here] is None and len(path) == len(keys) and path:
                levels[here] = _heading_level(doc)
    return tuple(
        dataclasses.replace(section, positions=tuple(pieces), level=level)
        for section, pieces, level in zip(sections, own, levels)
    )
