---
title: "corpus: text of a web page that stands in a div, a th or a dd is lost without a word"
status: open
kind: "bug"
area: "scikitplot/corpus"
discovered_during: "PR 1567: chapters of EPUB books, which use the same path as web pages"
release_note: "required"
towncrier_section: "scikitplot.corpus"
towncrier_type: "fix"
towncrier_fragment: ""
---

# corpus: text of a web page that stands in a div, a th or a dd is lost without a word

## Summary

The readers of HTML pages take the text of the title, the headings and `p`,
`li`, `td`, `blockquote`, `pre` and `code`. All other text is dropped: directly
in a `div` or in the body, in the head cells of a table, in definition lists and
in captions. There is no warning, and `HTMLReader` has no `coverage` to ask.

## Why it matters

A page that writes its paragraphs as `<div>` gives nothing, or only its
headings. A table loses its column names, so its numbers mean nothing. The user
sees a page that was read.

## Current evidence

On main `b4e36005`, with beautifulsoup4 4.15:

```python
import tempfile
from pathlib import Path

import scikitplot.corpus._readers
from scikitplot.corpus._base import DocumentReader

page = """<html><body><h1>Title</h1><div>In a div.</div>Bare in the body.
<table><caption>In a caption.</caption><tr><th>In a th.</th><td>In a td.</td></tr></table>
<dl><dt>In a dt.</dt><dd>In a dd.</dd></dl>
<figure><figcaption>In a figcaption.</figcaption></figure>
<address>In an address.</address><p>In a p.</p></body></html>"""
path = Path(tempfile.mkdtemp()) / "page.html"
path.write_text(page, encoding="utf-8")
print([chunk["text"] for chunk in DocumentReader.create(path).get_raw_chunks()])
```

It prints `['Title', 'In a td.', 'In a p.']`: three of ten texts.

In real books this is most of the text. Of the 45 sample books of
`IDPF/epub3-samples` (commit `7651e200`), read by `EPUBReader` through the same
path and scored with `reader_benchmark.py`, eight lose more than half of their
words: Mahabharata all of 2.4 million, The Waste Land 65 percent.

The history of the area names a part of this under PR 1527 ("`HTMLReader` gives
nothing for a page of bare `<div>` elements"); it had no note.

## Root cause / current understanding

`_BODY_TAGS` in `_readers/_html.py` is a list of elements to take, and
`_html_chunks` walks past the text of every other element. Adding `div` to the
list does not repair it: only the outermost listed element of a nest is taken,
so a page inside one `div` would become one piece.

## Expected behavior

Every text that a browser shows is in a piece, once. Text that stands directly
in an element that also holds listed elements becomes a piece of its own, in
its place in the order. If something is still left out, the reader says so.

## Affected paths and ownership

- `scikitplot/corpus/_readers/_html.py` (`_BODY_TAGS`, `_html_chunks`)
- used by `HTMLReader`, `WebReader`, `MHTMLReader`, `CHMReader`, `EPUBReader`
- Owner: `maintenances/corpus/`

`EPUBReader` tells the loss today: `part_problems` gives `"text-left-out"` for
the part. `_Page._see` in `_readers/_epub.py` holds the test for it.

## Constraints and non-goals

An `extract_tags` that the caller gives keeps its meaning. The walk stays
linear (`test__hostile_samples.py`). Menus and page furniture are another
question: this note is about text that is lost, not about text that is too much.

## Edge cases to cover

- `<div>One<p>Two</p>three</div>`: three pieces, in this order.
- `<div>One <b>two</b> three</div>`: one piece.
- `<br>` between lines of a `div`.
- A table with `th` cells, a definition list, a figure with a caption.
- Scripts, styles, comments and templates stay out.

## Verification / acceptance criteria

- The script above gives all ten texts, each once.
- The eight sample books above reach a recall of 0.9 or more.
- `reader_snapshot.py` on real pages, main against the branch: pieces are only
  added, or the difference is explained.

## Documentation impact

`HTMLPageOptions.extract_tags`, the notes of `EPUBReader`, and "Books" in
`docs/source/user_guide/corpus/formats_and_export.rst`.

## Release-note promotion

`scikitplot.corpus`, type `fix`: the ids of documents change where a page gives
more pieces.
