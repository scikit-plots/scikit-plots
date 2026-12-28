#!/usr/bin/env python3
r"""
Compare the walk through the sections with the search by words, and with both.

For questions whose right section is known, asks each search over the same
pieces (``StructureChunker``) and counts how often a piece of that section is
in the answer: ``words`` (BM25 over the pieces), ``sections``
(``SectionRetriever``) and ``joined`` (both, by ``fuse_by_rank``). All answers
are cut at the same number of characters: without that, the search with the
larger pieces always wins.

Usage
-----
::

    python section_walk_benchmark.py                      # the user guide
    python section_walk_benchmark.py --chars 500 8000 --json
    python section_walk_benchmark.py --guide FOLDER --questions FILE.json

Each question is asked twice: in the documents of its own part of the guide
(the first folder of its file) and in all documents. ``FILE.json`` is a list of
``{"question", "file", "section"}``: ``file`` is relative to ``--guide``, and
``section`` is the title of the section that holds the answer. Exit status 1
when a question names a section that the guide does not have.

Notes
-----
**Developer.** The questions of ``section_walk_questions.json`` were written
before the first run and are not those that the settings were chosen with. The
package is imported in :func:`main`, never at import time, so the tests need no
build. ``PYTHONPATH`` may name a stand-in package
(``tools/maint_tools/submodule_check.py standin corpus DEST --with-auto``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "section_walk_questions.json"
GUIDE = HERE.parents[3] / "docs" / "source" / "user_guide"
MARKUP = {".rst": "rst", ".md": "markdown"}


def cut(documents: Iterable[Any], limit: int) -> list[Any]:
    """Return the documents that fit into *limit* characters, best first.

    A document that does not fit is left out and the next one is tried, as
    ``SectionRetriever`` does with ``max_chars``.
    """
    kept, left = [], limit
    for document in documents:
        if len(document.text) <= left:
            kept.append(document)
            left -= len(document.text)
    return kept


def holds(documents: Iterable[Any], file: str, section: str) -> bool:
    """Whether a piece of *section* of *file* is among *documents*."""
    return any(
        document.input_path == file
        and list(document.metadata.get("heading_path") or ())[-1:] == [section]
        for document in documents
    )


def part_of(file: str) -> str:
    """Return the part of the guide that *file* belongs to: its first folder."""
    return file.split("/", 1)[0]


def unknown_sections(documents: Sequence[Any], questions: Sequence[dict]) -> list[str]:
    """Return ``file: section`` of every question that has no right answer."""
    return [
        f"{q['file']}: {q['section']}"
        for q in questions
        if not holds(documents, q["file"], q["section"])
    ]


def measure(
    documents: Sequence[Any],
    questions: Sequence[dict],
    searches: Callable[[Sequence[Any]], dict[str, Callable[[str, int], list[Any]]]],
    limits: Sequence[int],
) -> list[dict[str, Any]]:
    """Return one row for each scope, limit and search.

    Parameters
    ----------
    documents : sequence
        Every piece of the guide.
    questions : sequence of dict
        ``question``, ``file`` and ``section``.
    searches : callable
        Gets the pieces to search and returns ``{name: search}``, where
        ``search(question, limit)`` returns pieces of at most *limit*
        characters together.
    limits : sequence of int
        The amounts of text to compare at.

    Returns
    -------
    list of dict
        ``scope``, ``chars``, ``search``, ``found``, ``questions`` and
        ``mean_chars``, the mean amount of text that was really returned.
    """
    everything = searches(documents)
    parts = {
        part: searches([d for d in documents if part_of(d.input_path) == part])
        for part in dict.fromkeys(part_of(q["file"]) for q in questions)
    }
    rows = []
    for scope in ("own part", "whole guide"):
        for limit in limits:
            for name in everything:
                found = size = 0
                for q in questions:
                    chosen = everything if scope == "whole guide" else parts[part_of(q["file"])]
                    answer = chosen[name](q["question"], limit)
                    found += holds(answer, q["file"], q["section"])
                    size += sum(len(d.text) for d in answer)
                rows.append(
                    {
                        "scope": scope,
                        "chars": limit,
                        "search": name,
                        "found": found,
                        "questions": len(questions),
                        "mean_chars": round(size / len(questions)),
                    }
                )
    return rows


def as_text(rows: Sequence[dict[str, Any]]) -> str:
    """Return *rows* as a table."""
    lines = [f"{'searched':<12} {'characters':>10} {'search':<9} {'found':>8} {'returned':>9}"]
    lines += [
        f"{r['scope']:<12} {r['chars']:>10} {r['search']:<9}"
        f" {r['found']:>3} of {r['questions']:<2} {r['mean_chars']:>8}"
        for r in rows
    ]
    return "\n".join(lines)


def read_guide(folder: Path, corpus: Any) -> list[Any]:
    """Return the pieces of every ``.rst`` and ``.md`` file below *folder*."""
    documents = []
    for path in sorted(p for p in folder.rglob("*") if p.suffix in MARKUP and p.is_file()):
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            continue
        config = corpus.StructureChunkerConfig(markup=MARKUP[path.suffix])
        name = path.relative_to(folder).as_posix()
        documents += [
            corpus.CorpusDocument.create(name, i, chunk.text, metadata=dict(chunk.metadata))
            for i, chunk in enumerate(corpus.StructureChunker(config).chunk(text).chunks)
        ]
    return documents


def all_searches(corpus: Any) -> Callable[[Sequence[Any]], dict[str, Any]]:
    """Return the *searches* argument of :func:`measure` for the package."""

    def searches(documents: Sequence[Any]) -> dict[str, Any]:
        config = corpus.RetrievalConfig(match_mode="keyword", top_k=max(1, len(documents)))
        index = corpus.RetrievalIndex(config)
        index.build(documents)
        walks: dict[int, Any] = {}

        def words(question: str, limit: int) -> list[Any]:
            return cut((hit.doc for hit in index.search(question)), limit)

        def sections(question: str, limit: int) -> list[Any]:
            # As many sections as fit, so that all give back the same amount.
            walk = walks.setdefault(
                limit,
                corpus.SectionRetriever(index, max_chars=limit, max_sections=len(documents)),
            )
            return [hit.doc for hit in walk.retrieve(question)]

        def joined(question: str, limit: int) -> list[Any]:
            walk = corpus.SectionRetriever(
                index, max_chars=None, max_sections=len(documents)
            )
            fused = corpus.fuse_by_rank(
                [
                    corpus.LexicalRetriever(index).retrieve(question, config),
                    walk.retrieve(question, config),
                ],
                top_k=len(documents),
            )
            return cut((hit.doc for hit, _score, _legs in fused), limit)

        return {"words": words, "sections": sections, "joined": joined}

    return searches


def main(argv: Sequence[str] | None = None, *, corpus: Any = None) -> int:
    """Command line; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--guide", type=Path, default=GUIDE)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--chars", type=int, nargs="+", default=[1000, 2000, 4000])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.guide.is_dir():
        parser.error(f"{args.guide} is not a folder")
    if min(args.chars) < 1:
        parser.error("--chars must be at least 1")
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if corpus is None:
        from scikitplot import corpus  # noqa: PLC0415
    documents = read_guide(args.guide, corpus)
    unknown = unknown_sections(documents, questions)
    if unknown:
        print("no such section:\n  " + "\n  ".join(unknown), file=sys.stderr)  # noqa: T201
        return 1
    rows = measure(documents, questions, all_searches(corpus), args.chars)
    print(json.dumps(rows, indent=1) if args.json else as_text(rows))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
