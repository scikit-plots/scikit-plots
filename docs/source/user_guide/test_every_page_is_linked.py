"""
Every page of the user guide stands in a toctree.

A page that no toctree names is built, but it is in no sidebar: a reader finds
it only by the search. The checks inside the guides look for the name of a page
anywhere in its index, so for them a sentence that mentions the page is enough.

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


def _entries(text: str) -> list[str]:
    """
    Return what the toctrees of a page name.

    Parameters
    ----------
    text : str
        The source of the page.

    Returns
    -------
    list of str
        Targets as they are written, for ``Title <target>`` the target.
    """
    found: list[str] = []
    lines = text.splitlines()
    hidden = tree = None  # the indent of a comment or example, and of a toctree
    for number, line in enumerate(lines):
        body = line.strip()
        if not body:
            continue
        indent = len(line) - len(line.lstrip())
        if hidden is not None and indent > hidden:
            continue
        hidden = None
        if tree is not None and indent > tree:
            if not body.startswith(":"):
                found.append(re.sub(r"^.*<(.+)>$", r"\1", body))
            continue
        tree = indent if body == ".. toctree::" else None
        # ".." alone before an empty line is a comment without a text.
        empty = body == ".." and not "".join(lines[number + 1 : number + 2]).strip()
        shown = body.endswith("::") and not body.startswith("..")
        if (_COMMENT.match(body) and not empty) or _EXAMPLE.match(body) or shown:
            hidden = indent
    return found


def _lost_pages(guide: Path) -> list[str]:
    """
    Return the pages of a guide that no toctree names.

    Parameters
    ----------
    guide : Path
        The folder of the guide. Its own ``index.rst`` is named from outside.

    Returns
    -------
    list of str
        Paths below `guide`. A page that says ``:orphan:`` is alone on purpose.
    """
    texts = {page: page.read_text(encoding="utf-8") for page in guide.rglob("*.rst")}
    named = {(guide / "index.rst").resolve()}
    for page, text in texts.items():
        for entry in _entries(text):
            if "://" in entry:
                continue
            inside = entry[1:] if entry.startswith("/") else entry
            start = guide.parent if entry.startswith("/") else page.parent
            pattern = inside[:-4] if inside.endswith(".rst") else inside
            named.update(found.resolve() for found in start.glob(pattern + ".rst"))
    return sorted(
        page.relative_to(guide).as_posix()
        for page, text in texts.items()
        if page.resolve() not in named and ":orphan:" not in text.splitlines()
    )


def test_every_page_is_in_a_toctree() -> None:
    lost = _lost_pages(GUIDE)
    assert not lost, (
        f"no toctree names {', '.join(lost)}: add the page to the index of its "
        "guide, or start it with ':orphan:' when it is meant to stand alone"
    )


def test_a_sentence_a_comment_or_an_example_does_not_link_a_page(tmp_path) -> None:
    guide = tmp_path / "source" / "user_guide"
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
    for name, text in pages.items():
        page = guide / f"{name}.rst"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(text, encoding="utf-8")
    lost = ["code.rst", "comment.rst", "example.rst", "sentence.rst"]
    assert _lost_pages(guide) == lost
