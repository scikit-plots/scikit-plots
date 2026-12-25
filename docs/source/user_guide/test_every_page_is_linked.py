"""
Every page of the user guide stands in a toctree, and every entry has its page.

A page that no toctree names is built, but it is in no sidebar: a reader finds
it only by the search. The checks inside the guides look for the name of a page
anywhere in its index, so for them a sentence that mentions the page is enough.
An entry without a page is only a warning of the build, and nobody reads it.

The sources are read as text. Neither Sphinx nor the package is needed.
"""

from __future__ import annotations

import re
from pathlib import Path

GUIDE = Path(__file__).resolve().parent

# What starts here is no markup, and neither is what is indented below it:
# a comment, or an example that is only shown.
_COMMENT = re.compile(r"\.\.(?!\s+(?:[\w:.+-]+::|[_\[|]))(?:\s|$)")
_EXAMPLE = re.compile(r"\.\. (?:code|code-block|sourcecode|parsed-literal|raw)::")


def _toctree(block: list[str]) -> list[tuple[str, bool]]:
    """
    Return the entries of one toctree.

    Parameters
    ----------
    block : list of str
        What is indented below ``.. toctree::``, without the indent.

    Returns
    -------
    list of (str, bool)
        The target as it is written, for ``Title <target>`` the target, and
        whether it is a pattern. ``*``, ``?`` and ``[`` make one only when the
        toctree says ``:glob:``; else they belong to the name of a page.
    """
    # The options end at the first empty line, as Sphinx reads them.
    end = block.index("") if "" in block else len(block)
    first = next((n for n in range(end) if block[n].startswith(":")), end)
    glob = any(line.startswith(":glob:") for line in block[first:end])
    found = []
    for entry in filter(None, block[:first] + block[end:]):
        titled = re.match(r".+?\s*<([^<]*)>$", entry)
        if titled:
            found.append((titled[1], False))
        else:
            found.append((entry, glob and re.search(r"[*?[]", entry) is not None))
    return found


def _entries(text: str) -> list[tuple[str, bool]]:
    """
    Return what the toctrees of a page name.

    Parameters
    ----------
    text : str
        The source of the page.

    Returns
    -------
    list of (str, bool)
        The entries of all toctrees, as :func:`_toctree` returns them.
    """
    blocks: list[list[str]] = []
    lines = text.splitlines()
    hidden = tree = None  # the indent of a comment or example, and of a toctree
    for number, line in enumerate(lines):
        body = line.strip()
        if not body:
            if tree is not None:
                blocks[-1].append("")
            continue
        indent = len(line) - len(line.lstrip())
        if hidden is not None and indent > hidden:
            continue
        hidden = None
        if tree is not None and indent > tree:
            blocks[-1].append(body)
            continue
        tree = None
        if body == ".. toctree::":
            tree = indent
            blocks.append([])
        # ".." alone before an empty line is a comment without a text.
        empty = body == ".." and not "".join(lines[number + 1 : number + 2]).strip()
        shown = body.endswith("::") and not body.startswith("..")
        if (_COMMENT.match(body) and not empty) or _EXAMPLE.match(body) or shown:
            hidden = indent
    return [entry for block in blocks for entry in _toctree(block)]


def _lost(guide: Path) -> tuple[list[str], list[str]]:
    """
    Compare the pages of a guide with what its toctrees name.

    Parameters
    ----------
    guide : Path
        The folder of the guide. Its own ``index.rst`` is named from outside.

    Returns
    -------
    pages : list of str
        Paths below `guide` that no toctree names. A page that says
        ``:orphan:`` is alone on purpose.
    entries : list of str
        ``page: entry`` for each entry without a page. An entry that leads out
        of `guide` is not judged: the build may write its page.
    """
    guide = guide.resolve()
    pages = {page: page.resolve() for page in guide.rglob("*.rst")}
    texts = {page: page.read_text(encoding="utf-8") for page in pages}
    named = {(guide / "index.rst").resolve()}
    dead = []
    for page, text in texts.items():
        for entry, pattern in _entries(text):
            if "://" in entry or entry == "self":
                continue
            start = guide.parent if entry.startswith("/") else page.parent
            name = entry.lstrip("/")
            name = name if name.endswith(".rst") else f"{name}.rst"
            meant = start.glob(name) if pattern else [start / name]
            # A page does not name itself.
            found = {one.resolve() for one in meant} & set(pages.values())
            found.discard(pages[page])
            named |= found
            if not found and guide in (start / name).resolve().parents:
                dead.append(f"{page.relative_to(guide).as_posix()}: {entry}")
    lost = [
        page.relative_to(guide).as_posix()
        for page, text in texts.items()
        if pages[page] not in named and ":orphan:" not in text.splitlines()
    ]
    return sorted(lost), sorted(dead)


def test_every_page_is_in_a_toctree() -> None:
    lost, _ = _lost(GUIDE)
    assert not lost, (
        f"no toctree names {', '.join(lost)}: add the page to the index of its "
        "guide, or start it with ':orphan:' when it is meant to stand alone"
    )


def test_every_entry_has_its_page() -> None:
    _, dead = _lost(GUIDE)
    assert not dead, (
        f"there is no page for {', '.join(dead)}: take the entry out of the "
        "toctree, or give it the new name of the page"
    )


def _write(guide: Path, pages: dict[str, str]) -> Path:
    """Write pages below *guide*, and return it."""
    for name, text in pages.items():
        page = guide / f"{name}.rst"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(text, encoding="utf-8")
    return guide


def test_a_sentence_a_comment_or_an_example_does_not_link_a_page(tmp_path) -> None:
    index = """\
Guide
=====

See :doc:`sentence` and sentence.

..
   A comment.

   .. toctree::

      comment

.. code-block:: rst

   .. toctree::

      code

Write it like this::

   .. toctree::

      example

..

.. grid:: 1

   .. grid-item-card::

      .. toctree::
         :maxdepth: 2

         plain
         ./suffix.rst
         With a title <deep/index>
         /user_guide/absolute
         https://example.org
         self

      .. toctree::
         :glob:

         many/*
"""
    pages = {
        "index": index,
        "plain": "",
        "suffix": "",
        "deep/index": ".. toctree::\n\n   ../up\n   child\n",
        "deep/child": "",
        "up": "",
        "absolute": "",
        "many/one": "",
        "many/two": "",
        "alone": ":orphan:\n\nAlone\n=====\n",
        "sentence": "",
        "comment": "",
        "code": "",
        "example": "",
    }
    guide = _write(tmp_path / "source" / "user_guide", pages)
    lost = ["code.rst", "comment.rst", "example.rst", "sentence.rst"]
    assert _lost(guide) == (lost, [])


def test_a_star_is_a_pattern_only_where_the_toctree_says_so(tmp_path) -> None:
    index = """\
.. toctree::
   :maxdepth: 1

   plain/*
   plain/on?
   Title <plain/[o]ne>

.. toctree::
   :caption: The option comes too late here

   late/*

   :glob:

.. toctree::
   :glob:

   many/*
   none/*
   t?p
   [c]ap
   Title <many/o*>
"""
    pages = {"index": index, "plain/one": "", "late/one": "", "many/one": ""}
    pages.update({"top": "", "cap": ""})
    lost, dead = _lost(_write(tmp_path / "user_guide", pages))
    assert lost == ["late/one.rst", "plain/one.rst"]
    entries = [":glob:", "late/*", "many/o*", "none/*"]
    entries += ["plain/*", "plain/[o]ne", "plain/on?"]
    assert dead == [f"index.rst: {entry}" for entry in entries]


def test_an_entry_without_a_page_is_noticed(tmp_path) -> None:
    index = """\
.. toctree::

   kept
   part/index
   gone
   Its title <gone_with_title.rst>
   /user_guide/gone_from_the_top
   ../elsewhere/written_by_the_build
   /elsewhere/also_written
   https://example.org/gone
   self
"""
    part = ".. toctree::\n\n   ../kept\n   gone_too\n   index\n"
    guide = tmp_path / "source" / "user_guide"
    _write(guide, {"index": index, "kept": "", "part/index": part})
    lost, dead = _lost(guide)
    assert lost == []
    assert dead == [
        "index.rst: /user_guide/gone_from_the_top",
        "index.rst: gone",
        "index.rst: gone_with_title.rst",
        "part/index.rst: gone_too",
        "part/index.rst: index",
    ]
