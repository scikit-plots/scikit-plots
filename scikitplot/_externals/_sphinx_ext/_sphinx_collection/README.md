# Shared collection browser controls

`_sphinx_collection` owns the progressive browser UI for searchable/interactive
Sphinx card collections. Provider adapters must contribute metadata and options;
they must not create a second search toolbar.

## UI ownership

- `_sphinx_collection`: search/disclosure shell, local filtering, facets, sorting,
  how a long list goes on, chips/suggestions, optional
  saved view/additions, add/export/revert controls. Also the link that stands in
  the place of a video, for every extension that shows one.
- `_sphinx_gallery_grid`: static card/grid rendering and the single
  `sk-collection` DOM root.
- `_sphinx_youtube_gallery`: typed YouTube catalog adapter that forwards the
  collection options to `gallery-grid`.
- `_sphinx_youtube_core`: provider grammar/reference primitives only; no UI.
- `_sphinxcontrib_youtube`: leaf player directives only; no collection UI. Where
  a player loads after a press, it writes the link of `player.py`.

## Compact control contract

The browser enhancement has one controller and two presentation variants.
`collection_search_variant = "pill-overflow"` is the site-wide default;
`"classic"` keeps the original rounded-rectangle field and chevron. A specific `gallery-grid` / `youtube-gallery` may override the presentation with
`:search-variant:` (or the underscore alias `:search_variant:`). Authors may also
use the concise activation forms `:searchable: classic` or
`:interactive: pill-overflow`; the old valueless forms remain valid and inherit the
global default. If multiple forms specify different variants, the build fails closed.
A standalone variant option never activates controls by itself: `:searchable:` or
`:interactive:` remains required.

Equivalent per-directive examples:

```rst
.. gallery-grid::
   :interactive: classic

.. gallery-grid::
   :interactive:
   :search_variant: classic

.. youtube-gallery:: ./_data/youtube.yaml
   :searchable: pill-overflow
```

For `ai-topic-explorer`, search is intrinsic to the explorer, so only the
presentation override is needed: `:search_variant: classic` (or the hyphenated
alias). Its fallback remains `ai_learn_explorer_search_variant`.

```text
pill-overflow (default)
[ pill search input               | search icon ] [ ⋮ ]
---------------------------------------------------------
long-form controls when expanded
result metadata

classic
[ search input                    | search icon ] [ chevron ]
-------------------------------------------------------------
long-form controls when expanded
result metadata
```

The result count/status is a document-owned live region immediately after the
controls shell, matching AI Learn's controls → status → results ordering. The
directive emits that status placeholder as a sibling before JavaScript runs; the
browser asset inserts the controls immediately before it and only updates the
existing status text. The count is therefore never a child of the collapsed
search shell. When the options panel is expanded, it remains inside the controls
shell and the live count follows the panel. The search icon is part of the input surface. The chevron controls one in-flow panel inside the
same bordered shell; it does not open a second toolbar or popup. Typing filters
immediately, while submit/Enter remains an equivalent explicit action. IME
composition is not filtered until composition ends.

The shared Docutils status node carries an internal ownership sentinel. Adapters
such as ``youtube-gallery`` must use the shared ``is_document_status_node``
predicate rather than inspecting ``rawsource``: for ``nodes.raw`` the raw source
and rendered payload are distinct fields, and older code created the payload
with an intentionally empty raw-source string.
The expanded panel follows the same information hierarchy as AI Learn rather
than presenting every control at one visual level. **View** owns facets, sort, and Reset. Domain-specific capabilities live under **Gallery tools** as compact
nested panels such as Add, Browser preferences, and Export; a tool expands
across the available width when opened and collapses back into the tool grid
when closed. **Restore original gallery** is visually separated from ordinary
view reset because it also clears local additions and saved preferences.

There is no redundant Close button or explanatory footer. Escape collapses the
outer panel and returns focus to the disclosure; the overflow/chevron control
remains the primary explicit open/close control. The panel does not auto-close on arbitrary
outside pointer activity.


## How a long list goes on

A gallery with `:searchable:` or `:interactive:` shows its first twelve cards. The others come in one of three ways. The
lists of AI Learn use the same code and the same words.

| Way | What the reader sees | Choose it when |
|---|---|---|
| `press-then-scroll` (default) | **Show 12 more**; after one press the rest comes by itself | in doubt: whatever stands below the list can be reached, and nobody presses twice |
| `press` | **Show 12 more** at each press | something important stands below, or each card is expensive |
| `scroll` | it goes on by itself from the start, as a feed does | the list is the page |

```python
collection_show_more = "press-then-scroll"  # conf.py: every gallery
```

```rst
.. gallery-grid:: trees.yaml
   :interactive:
   :show-more: scroll
```

The rules, in `_static/sk-show-more.js`:

- The next cards come when the end is less than one window away, so nobody waits at the end.
- **A short rest comes along.** Up to half a step (six cards) is never left for a press of its own.
- **Whoever walks with Tab is not overtaken.** The button stays the next stop after the last card, and after it the rest of
  the page. A press leads the keyboard to the first new card. Whoever scrolls on, also with Page Down, goes on.
- **Back leads to the card that was left.** The number of cards is kept in the history entry of the page, not in its address.
- Another search, filter or order begins with its first twelve.
- What failed is not tried again by itself. The button waits.
- The line above the cards says how many were found and does not change when more are shown, so a screen reader does not
  repeat it.

A list hands `SK_SHOW_MORE` its button and a function that draws. It never counts, watches the scrolling or remembers a
place itself.

This is separate from the build-time options `:limit:` and `:offset:`, which decide what is in the page at all. Search,
filters and sorting work on every card of the page. Without scripts all cards are shown. One page still holds all its
cards (at most 5,000), so a larger collection needs pages of its own.

## A video loads after a press

A player of YouTube, Vimeo or PeerTube is a page of another company inside the page. In its place stands a link with the
name of the video, a sign for play and "Plays from YouTube". The directives `youtube`, `vimeo` and `peertube`, the cards of
`youtube-gallery`, the cards that readers add, and the lists and pages of AI Learn all have the same one.

```python
video_load = "press"  # conf.py: the default. "page" loads every player with the page
```

```rst
.. youtube:: JXtISpdDPNY
   :title: Principal Component Analysis in Python
   :load: page
```

The rules, in `_static/sk-player.js`:

- **Every video has a name**: its `:title:`, else the title of the card around it. Where the card shows that name already, the
  link does not show it again, but whoever listens hears it.
- **Nothing is asked before the press**, not even a picture. One press loads the player, starts it and takes the keyboard
  along. The player has the place of the link, so nothing on the page moves.
- **One player at a time.** The one before becomes its link again: no two sounds at once, and a page with a thousand videos
  holds one player.
- **A player that nobody can see ends**: behind a filter, another tab or a closed box, where nobody could stop it.
- **A moved player plays on** where the browser can move it as it is (`moveBefore`). Any other move would load it again, so
  there it ends. Whoever moves a node calls `SK_PLAYER.stop(node)` before such a move.
- **It is a link.** Without scripts, with Ctrl or the middle button, and on a page that is read from a disk it leads to the
  video. YouTube refuses to play inside a page that does not say where it is (error 153).
- On paper it is the name, the source and the address. The Markdown of a page has the name and the address too.

`player.py` writes the link for a page that is built, `SK_PLAYER.link` for a card that a script makes; a test compares the
two. The script and its style are loaded only by pages that can play a video.

Known limits: some phones want a second press inside the player, because they do not let a page start a sound in a frame.
The picture of a video is not shown, because it would have to come from YouTube too.

## Progressive-enhancement invariant

The collection CSS/JS are generated into the HTML builder's ``_static`` directory
and registered globally. Their content digest has two independent rebuild paths:

1. ``sk_collection_asset_revision`` is registered as a native Sphinx config value
   with rebuild scope ``"html"``. A changed CSS/JS digest therefore participates in
   Sphinx's own configuration comparison and forces HTML documents to be rewritten
   even when their RST sources are unchanged.
2. The extension also stores its digest in the Sphinx environment and watches whether
   ``builder-inited`` physically replaced an old output asset. This remains a
   defense-in-depth path for stale or externally modified build directories.

At ``build-finished`` the final emitted ``sk-collection.css`` and
``sk-collection.js`` are compared byte-for-byte with the current extension source.
The generated HTML is also checked: every searchable collection root must carry
the V4 contract class and exactly the document-owned status marker emitted by the
directive. A late overwrite, stale doctree, or mixed-version HTML/static pair fails
the build instead of silently publishing a count inside the collapsed controls.
Registration on one live Sphinx application remains digest-aware rather than a
one-way boolean.

The browser enhancement also stamps the collection root with
``data-sk-collection-status-placement="sibling"`` and
``data-sk-collection-ui-contract="controls-status-results-v4"``. This is a
diagnostic contract: a post-load DOM/MHTML snapshot can prove that the current
asset ran. The status node itself carries
``data-sk-collection-status-source="document"`` when it came from the directive;
a runtime-created status exists only as a backward-compatible fallback for HTML
built by an older extension.

The static gallery is complete without JavaScript. Browser controls only hide,
reorder, or add local cards after page load. Provider/network lookup remains an
explicit optional capability and is not required for ordinary search/filtering.
