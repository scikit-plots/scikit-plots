.. currentmodule:: scikitplot._externals._sphinx_ext._sphinx_ai_learn

.. _externals-sphinx-ext-sphinx-ai-learn-index:

======================================================================
Sphinx AI Learn
======================================================================

``_sphinx_ai_learn`` is the JSON-first materializer used by the Scikit-Plots
Learn documentation.  Canonical repository content is validated JSON; the
extension deterministically derives sibling RST during ``config-inited`` so the
same Sphinx build can discover and render the generated documents.

The central ownership rule is::

   canonical JSON  ->  generated RST  ->  Sphinx output

Edit the JSON authority, not generated RST.

Enable it
----------------------------------------------------------------------

::

   extensions += [
       "scikitplot._externals._sphinx_ext._sphinx_ai_learn",
   ]

   ai_learn_content_root = "learn-ai"
   ai_learn_site_id = "scikit-plots-learn"
   ai_learn_runtime = "none"       # or "assistant"
   ai_learn_media = False

``sphinx_design`` is loaded by the extension itself.  When media support is
enabled, the extension also loads the local gallery/player dependencies.  When
``ai_learn_runtime = "assistant"``, it loads the sibling AI Assistant extension.

Build-time guarantees
----------------------------------------------------------------------

Materialization is deliberately local and deterministic.  The build-time
materializer performs no model calls, network fetches, Git operations,
telemetry, or publication writes.

The materializer validates the canonical tree, writes only changed
extension-owned RST, and prunes stale RST only when that file is recognized as
extension-owned.  Publication is a separate lifecycle and must not be confused
with documentation compilation.

Important configuration
----------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Setting
     - Default
     - Meaning
   * - ``ai_learn_content_root``
     - ``"learn-ai"``
     - Canonical Learn content root below the Sphinx source tree.
   * - ``ai_learn_site_id``
     - ``"scikit-plots-learn"``
     - Logical site identifier used by the rendered runtime contracts.
   * - ``ai_learn_runtime``
     - ``"none"``
     - ``"none"``, ``"assistant"`` or ``"endpoint"``; invalid values fail configuration.
   * - ``ai_learn_explorer_search_variant``
     - ``"pill-overflow"``
     - How the search field of every list looks: ``"pill-overflow"`` or ``"classic"``.
   * - ``ai_learn_show_more``
     - ``"press-then-scroll"``
     - How a long list goes on: by itself after one press of **Show 12 more**, at each press (``"press"``), or by
       itself from the start (``"scroll"``).  A ``dict`` gives each kind its own way, for example
       ``{"video": "press", "*": "scroll"}``.
   * - ``ai_learn_media``
     - ``False``
     - Shows the films that are on YouTube.  Each loads after a press; ``video_load = "page"`` loads them with the page.
   * - ``ai_learn_media_store``
     - ``{}``
     - Where recordings, films, pictures and documents are kept; see `Where media files are kept`_.
   * - ``ai_learn_buttons_ratings``
     - left/right balanced mapping
     - Controls reviewed-count placement in the compact Learn feedback buttons.

Where media files are kept
----------------------------------------------------------------------

A few small files can stay in ``_static``.  Recordings and films soon fill a repository, and Git never
forgets one.  So each kind of file can have a repository of its own, named after the site, on any platform, with as
many copies as you want:

.. code-block:: python

   ai_learn_media_store = {
       "site": "https://github.com/lab/course",
       "image": ["github", "github"],         # lab/course-image and lab/course-image-backup
       "audio": ["huggingface", "github"],    # lab/course-audio and lab/course-audio-backup
       "video": ["youtube", "huggingface"],   # YouTube shows it, lab/course-video keeps the file
   }

The first place is the main one.  When it does not answer, the page plays the copy.  With only ``"site"``, documents,
pictures and recordings are expected on the platform of the site, and films on YouTube and Hugging Face.  A repository is
needed only when a record names a file of its kind.

A place is ``github``, ``gitlab``, ``codeberg``, ``bitbucket`` or ``huggingface``, one of these with a name
(``github:lab/sounds``), an address of any other server or cloud (``https://media.example.org/{path}``), or a folder for a
site on a disk or without a network (``/_static/media``, ``../media``).

Bring a file in with one command.  It names the file after its content, writes its record, and puts a receipt beside it that
says which sources and which model it was made from:

.. code-block:: bash

   python -m scikitplot._externals._sphinx_ext._sphinx_ai_learn._media_cli add talk.mp3 \
       --root docs/learn-ai --to ../course-audio --title "Ridge in five minutes" --about topic-ridge

Every build writes ``_static/learn-media.json``, the list of all files and their places.  With it anybody can ask, without a
checkout or a key, whether every place still has every file, and fill a copy or a folder for a site without a network:

.. code-block:: bash

   python -m scikitplot._externals._sphinx_ext._sphinx_ai_learn._media_cli check \
       https://course.readthedocs.io/en/latest/_static/learn-media.json
   python -m scikitplot._externals._sphinx_ext._sphinx_ai_learn._media_cli copy \
       https://course.readthedocs.io/en/latest/_static/learn-media.json --to ../course-audio-backup --kind audio

Canonical content contracts
----------------------------------------------------------------------

The current materializer recognizes typed JSON contracts for structural pages,
records, record-owned sections, reusable topic prompts and reusable skills.
The normalized catalog is an in-memory graph derived from those files; it is
not a second repository ``catalog.json`` authority.

Record/section bodies remain data.  Where structural page layout is needed, a
bounded typed design-grid contract is used instead of accepting arbitrary raw
RST directives from JSON.

Generated directives
----------------------------------------------------------------------

The extension registers ``ai-learn`` plus the page/record directives used by
materialized RST, including topic, media, prompt, skill, explorer and generation
surfaces.  Normal content authors should not treat those directives as the
canonical authoring format: they are an implementation target of the JSON
materializer.

Include versus toctree composition
----------------------------------------------------------------------

Record JSON can choose between two derived-document layouts:

* default include composition keeps one navigable parent and treats child RST
  as orphan/no-search fragments;
* optional toctree composition makes children normal navigable documents.

Both modes derive from the same JSON contracts.  Changing navigation policy
should not require duplicating content authority.

Validation failures
----------------------------------------------------------------------

Unknown fields, unsafe document targets, invalid runtime values and unsupported
layout values fail validation instead of being silently ignored.  This is
intentional: a documentation build should expose schema drift before publishing
partially interpreted Learn content.
