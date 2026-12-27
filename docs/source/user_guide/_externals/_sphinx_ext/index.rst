..
   "navigation_depth": 3,  # Allow up to four levels in the left sidebar
   "show_nav_level": 1,    # as the initially shown levels left-hand, in-page TOC, to set how many levels are expanded initially.
   "show_toc_level": 1,    # as the initially shown levels right-hand, in-page TOC, to set how many levels are expanded initially.
   For the left .bd-sidebar-primary, set PyData’s navigation_depth to the deepest level you want anywhere—4 in your case.
   That option is site-wide. Then use :maxdepth: on each section’s toctree to limit particular branches to 3 or 4 levels.
   Sphinx uses :maxdepth: to limit the document tree; :tocdepth: is for the page’s right-hand, within-page TOC.
   https://www.sphinx-doc.org/en/master/usage/restructuredtext/field-lists.html#special-metadata-fields

.. Navigation tree:
   Put :maxdepth: inside a .. toctree:: directive.
   It controls how many levels of linked pages appear in that navigation tree.
   For example, :maxdepth: 4 shows up to four levels.
   It only changes what is displayed; it does not remove or disable deeper pages.
   :tocdepth: 2 → document links:  X → Y → Z → T

.. This page's table of contents:
   Put :tocdepth: near the top of this .rst file.
   It controls how many levels of this page's headings appear in its table of contents.
   It does not change the navigation tree or limit child pages.
   :tocdepth: 2 → headings inside a page:  up to 2 heading levels

..
  https://devguide.python.org/documentation/markup/#sections
  https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html#sections
  # with overline, for parts    : ######################################################################
  * with overline, for chapters : **********************************************************************
  = for sections                : ======================================================================
  - for subsections             : ----------------------------------------------------------------------
  ^ for subsubsections          : ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  " for paragraphs              : """"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

..
  # https://rsted.info.ucl.ac.be/
  # https://www.sphinx-doc.org/en/master/usage/restructuredtext/directives.html#paragraph-level-markup
  # https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html#footnotes
  # https://documatt.com/restructuredtext-reference/element/admonition.html
  # attention, caution, danger, error, hint, important, note, tip, warning, admonition, seealso
  # versionadded, versionchanged, deprecated, versionremoved, rubric, centered, hlist

.. currentmodule:: scikitplot._externals._sphinx_ext

.. _externals-sphinx-ext-index:
.. _externals_-sphinx_ext_-index:

======================================================================
Bundled Sphinx extensions (experimental)
======================================================================

``scikitplot._externals._sphinx_ext`` is Scikit-Plots' private namespace for
bundled documentation extensions and the small support libraries shared by
those extensions.  The namespace is intentionally lazy: importing
``scikitplot._externals._sphinx_ext`` does not eagerly import Sphinx or every
optional dependency.

These modules are useful to projects that build the Scikit-Plots documentation
stack, but the leading underscore is significant.  Treat them as experimental
integration APIs rather than as the stable plotting API of Scikit-Plots.
Pin Scikit-Plots when a documentation deployment depends on their exact
configuration or generated markup.

..
  .. toctree::
    :hidden:
    :maxdepth: 2

    ANSI Sanitizer <_ansi_sanitizer/index>
    PyData Component List <_pydata_component_list/index>
    Sphinx AI Assistant <_sphinx_ai_assistant/index>
    Sphinx AI Learn <_sphinx_ai_learn/index>
    Sphinx Collection <_sphinx_collection/index>
    Sphinx Feedback <_sphinx_feedback/index>
    Sphinx Gallery Grid <_sphinx_gallery_grid/index>
    Sphinx-Gallery JupyterLite <_sphinx_gallery_jupyterlite/index>
    Sphinx Jinja Render <_sphinx_jinja_render/index>
    Sphinx LLM <_sphinx_llm/index>
    Raw files <_sphinx_rawfiles/index>
    Sphinx YouTube Core <_sphinx_youtube_core/index>
    Sphinx YouTube Gallery <_sphinx_youtube_gallery/index>
    Sphinx Video Directives <_sphinxcontrib_youtube/index>

.. grid:: 1 1 1 1

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **ansi-sanitizer**
      ^^^
      .. toctree::
        :maxdepth: 2

        ANSI Sanitizer <_ansi_sanitizer/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **pydata-component-list**
      ^^^
      .. toctree::
        :maxdepth: 2

        PyData Component List <_pydata_component_list/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **sphinx-ai-assistant**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx AI Assistant <_sphinx_ai_assistant/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **sphinx-ai-learn**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx AI Learn <_sphinx_ai_learn/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **sphinx-collection**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx Collection <_sphinx_collection/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **sphinx-feedback**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx Feedback <_sphinx_feedback/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **sphinx-gallery-grid**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx Gallery Grid <_sphinx_gallery_grid/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **sphinx-jupyterlite**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx-Gallery JupyterLite <_sphinx_gallery_jupyterlite/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **sphinx-jinja**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx Jinja Render <_sphinx_jinja_render/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **sphinx-llm**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx LLM <_sphinx_llm/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **sphinx-rawfiles**
      ^^^
      .. toctree::
        :maxdepth: 2

        Raw files <_sphinx_rawfiles/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **youtu.be-core**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx YouTube Core <_sphinx_youtube_core/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **youtu.be-gallery**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx YouTube Gallery <_sphinx_youtube_gallery/index>

   .. grid-item-card::
      :columns: 12 12 6 6
      :padding: 2

      **youtu.be**
      ^^^
      .. toctree::
        :maxdepth: 2

        Sphinx Video Directives <_sphinxcontrib_youtube/index>

How to enable an extension
----------------------------------------------------------------------

Use the installed Scikit-Plots namespace in ``conf.py``::

   extensions = [
       "scikitplot._externals._sphinx_ext._sphinx_gallery_grid",
   ]

A source checkout can also expose the same tree as ``_sphinx_ext`` for
standalone documentation development.  Use **one namespace authority per
Sphinx application**.  Do not mix ``_sphinx_ext.*`` and
``scikitplot._externals._sphinx_ext.*`` registrations in the same build.

When a setting does nothing
----------------------------------------------------------------------

Sphinx passes over a name in ``conf.py`` that no extension registered.  The
bundled extensions look for such a name when it begins like their own
settings, for example ``ai_assistant_`` or ``feedback_``, and the build says so
once::

   WARNING: conf.py: no extension knows the setting 'feedback_positon', so it
   does nothing. The nearest name is 'feedback_position'.

* **Misspelled?**  Take the name that the warning gives.
* **No name given?**  The setting was probably removed.  Delete the line.
* **A value of your own?**  Put an underscore in front of its name.  Functions,
  classes and imported modules are left alone under any name.
* **On purpose?**  For a site that is built with several versions, switch the
  warning off::

     suppress_warnings = ["scikitplot.unknown_setting"]

A build with ``-W`` stops at this warning, as at any other.  A setting of a
bundled extension that the site does not load is not told, and neither is a
mistake in the first part of a name, such as ``ai_asistant_``.

Choose the owner by task
----------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 42 32

   * - Task
     - Use
     - Registration
   * - Remove terminal control sequences from LaTeX output
     - :doc:`ANSI sanitizer <_ansi_sanitizer/index>`
     - Direct Sphinx extension
   * - List installed PyData Sphinx Theme components
     - :doc:`PyData component list <_pydata_component_list/index>`
     - Direct Sphinx extension
   * - Markdown export, AI links, assistant panel and related integrations
     - :doc:`Sphinx AI Assistant <_sphinx_ai_assistant/index>`
     - Direct Sphinx extension
   * - JSON-first Learn content materialization
     - :doc:`Sphinx AI Learn <_sphinx_ai_learn/index>`
     - Direct Sphinx extension
   * - Page feedback UI and feedback service contract
     - :doc:`Sphinx Feedback <_sphinx_feedback/index>`
     - Direct Sphinx extension
   * - Structured YAML card galleries
     - :doc:`Gallery Grid <_sphinx_gallery_grid/index>`
     - Direct Sphinx extension
   * - JupyterLite notebook preparation for Sphinx-Gallery
     - :doc:`Sphinx-Gallery JupyterLite helpers <_sphinx_gallery_jupyterlite/index>`
     - Extension plus Sphinx-Gallery callables
   * - Render ``*.rst.template`` files and inject a REPL URL
     - :doc:`Jinja RST renderer <_sphinx_jinja_render/index>`
     - Direct Sphinx extension
   * - Machine-consumable Markdown and ``llms.txt`` artifacts
     - :doc:`Sphinx LLM <_sphinx_llm/index>`
     - Experimental, maintenance-gated extension
   * - Copy files into the site as they are
     - ``html_extra_path`` of Sphinx itself.  For older sites:
       :doc:`Raw files <_sphinx_rawfiles/index>`
     - Direct Sphinx extension, not needed for a new site
   * - Generic filtering, grouping and browser controls
     - :doc:`Collection engine <_sphinx_collection/index>`
     - Support library; do not register directly
   * - YouTube reference parsing and player-option validation
     - :doc:`YouTube core <_sphinx_youtube_core/index>`
     - Support library; do not register directly
   * - Catalog-driven YouTube galleries
     - :doc:`YouTube Gallery <_sphinx_youtube_gallery/index>`
     - Direct Sphinx extension
   * - Individual YouTube, Vimeo and PeerTube players
     - :doc:`Video directives <_sphinxcontrib_youtube/index>`
     - Direct Sphinx extension

Extension relationships
----------------------------------------------------------------------

The collection/video stack deliberately has one owner for each concern::

   _sphinx_youtube_core       provider grammar and leaf-player options
              |
   _sphinxcontrib_youtube     individual video players
              |
   _sphinx_youtube_gallery    YouTube catalog/query adapter
              |
   _sphinx_gallery_grid       generic cards/layout
              |
   _sphinx_collection         filtering/grouping/browser controls and assets

``_sphinx_youtube_gallery`` loads its required sibling extensions itself.
Projects may still register those dependencies explicitly, but should not
replace one layer with a second implementation of the same behavior.

Security and reproducibility
----------------------------------------------------------------------

Several extensions process documentation-authored YAML, URLs, generated files,
or remote-service configuration.  Follow these repository contracts:

* keep credentials and write-capable tokens out of ``conf.py`` and generated
  HTML;
* keep file-backed gallery data inside the documentation source tree;
* prefer deterministic build-time inputs and explicit opt-in network behavior;
* treat generated RST/Markdown as derived output when the owning extension
  identifies another source as canonical;
* do not infer that a missing aggregate, cache entry, or optional dependency is
  equivalent to a successful zero/empty result.

The child guides call out additional boundaries where they are part of the
implemented contract.
