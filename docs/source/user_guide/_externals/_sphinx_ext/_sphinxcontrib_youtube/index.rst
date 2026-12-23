.. currentmodule:: scikitplot._externals._sphinx_ext._sphinxcontrib_youtube

.. _externals-sphinx-ext-sphinxcontrib-youtube-index:

======================================================================
Sphinx video directives
======================================================================

``_sphinxcontrib_youtube`` is Scikit-Plots' vendored leaf-player layer.  It
registers individual ``youtube``, ``vimeo`` and ``peertube`` directives.  It
does not own gallery search, filtering, sorting or pagination; those behaviors
belong to the collection/gallery layers.

Enable it
----------------------------------------------------------------------

::

   extensions += [
       "scikitplot._externals._sphinx_ext._sphinxcontrib_youtube",
   ]

Do not also register another extension that owns the same ``youtube``, ``vimeo``
or ``peertube`` directive names in the same Sphinx application.

YouTube example
----------------------------------------------------------------------

::

   .. youtube:: https://www.youtube.com/watch?v=JXtISpdDPNY
      :title: Principal Component Analysis in Python
      :aspect: 16:9
      :width: 100%
      :privacy_mode:

The YouTube directive accepts supported watch/short/embed references in addition
to a bare video ID.  A start offset present in a recognized URL is carried into
the embed query instead of being discarded.

When a video loads
----------------------------------------------------------------------

A player is a page of YouTube, Vimeo or PeerTube inside your page.  In its place
stands a link with the title of the video and the words "Plays from YouTube".
Nothing is asked from there before the reader presses it.  One press loads the
player and starts the video; some phones want a second press in the player.

Without JavaScript, in a new tab, and on a page that is read from a disk, the
link leads to the video.  On paper it is the title and the address.

.. list-table::
   :header-rows: 1

   * - You want
     - Write
   * - every video to load after a press (default)
     - ``video_load = "press"`` in ``conf.py``
   * - every video to load with the page
     - ``video_load = "page"`` in ``conf.py``
   * - one video to differ from the site
     - ``:load: page`` or ``:load: press`` below its directive

There is one player at a time, and none plays on where nobody can see it: behind
a filter, another tab or a closed box.

Shared player options
----------------------------------------------------------------------

The leaf option contract is shared with the YouTube gallery and includes
``width``, ``height``, ``aspect``, ``align``, ``title``, ``privacy_mode``,
``url_parameters`` and ``load``.  Query strings are normalized and bounded by the
shared provider validator.

For YouTube, an enabled privacy mode uses the ``youtube-nocookie.com`` embed
host.  Give every video a ``:title:``: readers see it before they press, and a
screen reader names the player by it.  A video in a card needs none, because it
takes the title of the card.

Thumbnail downloads are opt-in
----------------------------------------------------------------------

``video_download_thumbnails`` defaults to ``False``.  Normal builds therefore
do not need remote thumbnail I/O.  When compatibility downloading is enabled,
additional limits bound request count, per-file bytes and total bytes.

This separation keeps an ordinary HTML build deterministic/offline with respect
to thumbnails unless the project explicitly chooses otherwise.

Other builders
----------------------------------------------------------------------

The extension provides builder-specific visitors rather than assuming every
builder can embed an iframe.  Validate HTML, LaTeX and EPUB output in a project
that relies on non-HTML publication, especially when changing player options or
thumbnail policy.
