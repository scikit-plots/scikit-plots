# Sphinx collection, gallery, and YouTube stack

## Scope

This guide covers the cooperating private extensions:

- `_sphinx_collection` — domain-agnostic selection, grouping, browser controls, status, assets, and shared presentation contracts.
- `_sphinx_gallery_grid` — public `gallery-grid` directive and card-grid rendering.
- `_sphinx_youtube_core` — dependency-light YouTube reference grammar and player option primitives; intentionally UI-free.
- `_sphinx_youtube_gallery` — typed YouTube catalog/query adapter that delegates rendering to `gallery-grid`.
- `_sphinxcontrib_youtube` — standalone leaf YouTube/Vimeo/PeerTube player directives.
- `_pydata_component_list` — PyData Sphinx Theme component-list inventory; intentionally separate from the generic gallery engine.

All live under:

`docs/source/scikitplot/_externals/_sphinx_ext/`

## Ownership model

The stack is intentionally layered:

`provider/reference data -> adapter/query -> gallery-grid -> shared collection browser`

Do not duplicate collection controls inside YouTube-specific code.

### `_sphinx_collection`

Owns:

- bounded YAML helpers used by collection consumers;
- filtering, sorting, grouping, pagination/selection;
- shared section rendering;
- browser metadata serialization;
- search/disclosure/filter/sort/add/export controls;
- how a long list goes on, for galleries and for AI Learn;
- the link in the place of a video, for every extension that shows one;
- collection CSS/JS asset lifecycle;
- the live result-status contract.

### `_sphinx_gallery_grid`

Owns the generic `gallery-grid` directive and conversion of validated records into Sphinx Design grid/card markup. Domain adapters normalize their records and delegate here.

### `_sphinx_youtube_core`

Owns YouTube URL/reference parsing and leaf-player option validation only. It must not create collection controls, match counts, or collection persistence state.

### `_sphinx_youtube_gallery`

Owns YouTube catalog normalization/querying and `youtube-gallery`. It delegates final grid/browser structure to `_sphinx_gallery_grid` and validates the shared collection contract rather than reimplementing it.

### `_sphinxcontrib_youtube`

Owns standalone video/player directives. It also contains the EPUB handler compatibility bridge needed when HTML-only node handlers from other extensions coexist with EPUB-specific media handling.

## Search/status DOM contract

The current shared UI contract is:

`controls-status-results-v4`

For an enhanced searchable collection, result status is **not inside the controls shell**. The intended structure is:

```html
<div class="sk-collection-controls" role="group">
  <!-- search row, disclosure button, options panel -->
</div>
<p class="sk-collection-status"
   data-sk-collection-status-source="document"
   role="status"
   aria-live="polite"
   aria-atomic="true">...</p>
<!-- result cards -->
```

This matches the AI Learn pattern: controls/form first, a separate live status row second, results third.

`_sphinx_gallery_grid` emits the document-owned status node. `_sphinx_collection._browser.is_document_status_node()` is the shared structural recognizer. Consumers must not scrape `rawsource` or search for HTML marker text themselves.

The browser runtime may create a fallback status only for backward compatibility with older generated markup; it must normalize that status to a sibling outside `.sk-collection-controls`.

## Search variants

The shared presentation names are:

- `pill-overflow`;
- `classic`.

`_search_variant.py` owns option validation and conflict resolution so directives cannot drift in accepted values or precedence.

Changing search presentation must not change status ownership: both variants use the same `controls -> status -> results` structure.


## How a long list goes on

The same three ways everywhere: `press-then-scroll` (default), `press`, `scroll`. What they do, and the rules that hold for
all of them, stand in `_sphinx_collection/README.md`, "How a long list goes on". To change them, change one of these:

| What | Where |
|---|---|
| the behavior in the browser | `_sphinx_collection/_static/sk-show-more.js` (`SK_SHOW_MORE`) |
| the names of the ways, the check of a setting, the script tag | `_sphinx_collection/show_more.py` |
| galleries | `collection_show_more`, `:show-more:` on `gallery-grid` and `youtube-gallery`; `assets.py` draws |
| AI Learn: catalog lists, prompts, skills | `ai_learn_show_more`, one way or one for each kind; `explorer.js` draws |
| AI Learn: bookmarks and collections | the same setting, kind `library`; `topic.js` draws |
| the pages that the build cuts | `page_count()` in `_sphinx_ai_learn/_materialize.py`: the same rule for a short rest |

Tests: `test_show_more_js.py` (each rule), `test_gallery_js.py`, `test_explorer_js.py`, `test_long_lists_js.py`; in a browser
the cases `gallery.*` and `catalogue.*`; mutations `sphinx_collection_show_more.json`.

`_sphinx_youtube_core` stays free of UI. `youtube-gallery` only hands the option on. Build-time `:limit:` and `:offset:`
decide which records are in the page; this decides how many of them are shown.

## A video loads after a press

What it does, and the rules, stand in `_sphinx_collection/README.md`, "A video loads after a press".

| What | Where |
|---|---|
| the behavior in the browser, and the link of a card that a script makes | `_sphinx_collection/_static/sk-player.js` (`SK_PLAYER`) |
| the link that the build writes, `video_load`, which pages get the script | `_sphinx_collection/player.py` |
| `:load:` on `youtube`, `vimeo`, `peertube`; `:video-load:` on `youtube-gallery` | `_sphinx_youtube_core/video_options.py` |
| where the link of a platform leads | `youtube.py` (`watch_link`), `peertube.py` |
| AI Learn: the lists | `list_context` in `_explorer.py`, `explorer-card.html`, `explorer.js` |
| the Markdown of a page | the rule `video-embed` in `_sphinx_ai_assistant/__init__.py`, and its driver in `ai-assistant.js` |

Tests: `test_player.py` and `test_player_js.py` in `_sphinx_collection`, `test_player.py` in `_sphinxcontrib_youtube`; in a
browser the cases `video.*`, `gallery.*video*` and `catalogue.video*`; mutations `sphinx_collection_player.json`.

## Asset and incremental-build lifecycle

Collection CSS/JS are extension-owned output assets. Their content revision and the collection UI contract participate in Sphinx HTML rebuild decisions.

The collection setup layer:

- computes the asset revision;
- writes/registers assets;
- marks affected HTML outdated when asset/UI contracts change;
- remembers the active revision in the Sphinx environment;
- verifies final emitted assets after the build.

This prevents a successful incremental build from silently serving an older collection runtime with new Python/directive code.

## Data and build safety

Collection inputs are bounded and path-confined. Do not reintroduce unrestricted file reads from directive arguments.

HTML rendering should remain deterministic and offline. Network acquisition/synchronization belongs in explicit tooling, not in ordinary HTML directive rendering.

When a data file is a real build dependency, note it to Sphinx so changes invalidate the page. Do not mark nonexistent optional files as dependencies in a way that makes every build perpetually outdated.

## YouTube reference rule

Use the typed parser in `_sphinx_youtube_core.reference` rather than regex-extracting an eleven-character substring from arbitrary URLs. A copied YouTube URL can simultaneously carry video, playlist, index, channel, tab, or wrapper context; consumers should receive a structured reference and decide what they support.

Unknown/new URL shapes should fail or degrade explicitly rather than silently resolving to a different valid video.

## Files to inspect first

- `_sphinx_collection/contract.py` — UI contract constants.
- `_sphinx_collection/_browser.py` — document browser/status metadata nodes.
- `_sphinx_collection/assets.py` — browser JS/CSS.
- `_sphinx_collection/setup.py` — asset revision and Sphinx lifecycle.
- `_sphinx_collection/select.py` — selection/filtering.
- `_sphinx_gallery_grid/directive.py` — grid directive and delegation surface.
- `_sphinx_youtube_core/reference.py` — URL/reference grammar.
- `_sphinx_youtube_core/video_options.py` — player option validation.
- `_sphinx_youtube_gallery/directive.py` — YouTube adapter/directive.
- `_sphinx_youtube_gallery/model.py`, `query.py`, `sync.py` — catalog model/query/acquisition tooling.
- `_sphinxcontrib_youtube/` — leaf media directives.

## Safe editing rules

1. Keep one owner for shared browser controls: `_sphinx_collection`.
2. Keep YouTube core UI-free.
3. Make `youtube-gallery` delegate rather than copy gallery rendering.
4. Preserve the document-owned status sibling outside `.sk-collection-controls`.
5. Use structural Docutils markers/predicates for cross-directive contracts, not brittle raw HTML scraping.
6. Update asset/UI revision contracts when incompatible generated output changes.
7. Test both `classic` and `pill-overflow` without changing their semantics accidentally.
8. Keep how many cards are shown separate from build-time selection, and preserve visual-order semantics.
9. Keep this file current-state only; do not add build/debug chronology.
