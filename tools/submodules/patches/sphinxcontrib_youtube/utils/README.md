# Patches to upstream `utils.py`, one change per part

`vendor_check.py patch` applies these in name order on top of upstream
`sphinxcontrib/youtube/utils.py` at the pin in `tools/Makefile`
(`sphinxcontrib_youtube`); they reverse in the opposite order. Each part is the
diff between two neighbouring states of the file, so it applies only after
the parts before it.

| Part | What it changes | Upstream? |
|---|---|---|
| `01-header` | Vendored-file banner, lint pragmas, licence lines. | No: local only. |
| `02-video-reference` | Watch, short and embed URLs resolve to one id through `_sphinx_youtube_core.reference`; a `t=`/`start=` offset in the URL becomes `start=` unless the author set one. | No: depends on `_sphinx_youtube_core`. |
| `03-shared-option-validators` | `option_spec` is `_sphinx_youtube_core`'s `LEAF_VIDEO_SPEC`, the validators the gallery uses too; `privacy_mode` understands explicit false values. | No: depends on `_sphinx_youtube_core`. |
| `04-located-errors` | A bad size, `:aspect:` or `:align:` is a located directive error, not a traceback; sizes must be positive. | Candidate. |
| `05-responsive-accessible-player` | The player keeps its aspect ratio at any width (CSS `aspect-ratio`), and the frame gets a `title` and `loading="lazy"`. | Candidate. |
| `06-opt-in-latex-thumbnails` | LaTeX thumbnail download is opt-in and bounded: HTTPS host allow-list, timeouts, no redirects, image type, per-file and total byte budgets, atomic writes, incremental purge, parallel merge. | Candidate (the timeout and the 404-saved-as-`.jpg` fix at least). |
| `07-spelling` | Two misspellings in docstrings and comments. | Candidate. |
| `08-visitor-arguments` | `visit_video_node_html` uses a `platform_url_privacy` passed to it (upstream overwrote it with the node's value first, so it had no effect); `additional_attr` defaults to `None`, not a shared `{}`, and refuses a non-mapping. | Candidate (the ignored argument). |
| `09-sphinx-5` | `status_iterator` is imported from its place before Sphinx 6.1 when `sphinx.util.display` does not exist; the extensions support Sphinx 5.0. | Candidate. |
| `10-press-to-play` | The player is a link until a reader presses it (`video_load`, `:load:`), through `_sphinx_collection.player`; a visitor passes the video's own page as `link`. | No: depends on `_sphinx_collection`. |

## When upstream changes `utils.py`

1. Move the pin and run `cd tools && make sphinxcontrib_youtube`.
2. If a part no longer applies, fix that part alone. Each later part was cut
   against the earlier ones, so re-cut the later parts from the new
   neighbouring states rather than editing them by hand.
3. Delete a part that upstream has merged, then re-cut the parts after it.
4. Check with `python -B tools/maint_tools/vendor_check.py repro
   sphinxcontrib_youtube`: noise only (the retrieval time).
