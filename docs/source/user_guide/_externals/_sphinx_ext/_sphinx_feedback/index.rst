.. currentmodule:: scikitplot._externals._sphinx_ext._sphinx_feedback

.. _externals-sphinx-ext-sphinx-feedback-index:

======================================================================
Sphinx Feedback
======================================================================

``_sphinx_feedback`` provides privacy-minimal page feedback for Sphinx HTML
sites.  The package separates a dependency-light request/event contract from
the Sphinx UI and optional standalone service.

Page feedback is disabled by default.  Enabling the extension alone does not
make page-view requests.

Enable page feedback
----------------------------------------------------------------------

.. code-block:: python

   extensions += ["scikitplot._externals._sphinx_ext._sphinx_feedback"]

   feedback_page_enabled = True
   feedback_site_id = "course"
   feedback_endpoint = "https://feedback.example.org/v1/feedback"
   feedback_events_dir = "_feedback/{channel}"

The endpoint is the service that takes the answers; see `Where answers are kept`_.  Every other setting has a default.
``python -m scikitplot._externals._sphinx_ext._sphinx_feedback init`` prints these lines and the settings of the service for
your site, after it has checked them.

.. seealso::

   * `Every setting, with its default <https://github.com/scikit-plots/scikit-plots/blob/main/scikitplot/_externals/_sphinx_ext/_sphinx_feedback/_example_conf.py>`__
   * `README of the extension <https://github.com/scikit-plots/scikit-plots/blob/main/scikitplot/_externals/_sphinx_ext/_sphinx_feedback/README.md>`__

Automatic placement and explicit mounts
----------------------------------------------------------------------

The extension can place feedback through theme-aware page/sidebar positions, or
a page can request an explicit mount::

   .. feedback::
      :layout: compact

``:layout:`` accepts only ``compact`` or ``full``.  Explicit mounts still
require ``feedback_page_enabled = True`` because that switch owns the page
assets and controller.

Core configuration
----------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 20 46

   * - Setting
     - Default
     - Meaning
   * - ``feedback_page_enabled``
     - ``False``
     - Master page-feedback switch.
   * - ``feedback_position``
     - ``"sidebar"``
     - Preferred automatic placement.
   * - ``feedback_page_main``
     - ``True``
     - Permit the main-page placement surface.
   * - ``feedback_quick_enabled``
     - ``True``
     - Show quick feedback actions.
   * - ``feedback_detailed_enabled``
     - ``True``
     - Enable detailed rating UI.
   * - ``feedback_comment_enabled``
     - ``True``
     - Enable the optional comment field.
   * - ``feedback_contributor_enabled``
     - ``True``
     - Enable contributor-related UI supported by the contract.
   * - ``feedback_counter_enabled``
     - ``True``
     - Allow reviewed aggregate counts to be shown.
   * - ``feedback_counter_source``
     - ``"embedded"``
     - Counter source policy.
   * - ``feedback_endpoint``
     - ``""``
     - Submission service endpoint.
   * - ``feedback_events_dir``
     - ``""``
     - Folder with the merged answers, seen from ``conf.py``.  Blank: no counters.
   * - ``feedback_channel``
     - from ``release``
     - The line of the documentation, such as ``dev`` or ``0.5``.
   * - ``feedback_site_id``
     - ``"docs"``
     - Logical site authority.
   * - ``feedback_include`` / ``feedback_exclude``
     - all / common utility pages excluded
     - Page-selection patterns.

Privacy and authority boundary
----------------------------------------------------------------------

A feedback event represents a reaction to a page, not a durable person
identity.  The extension does not need a page-view request in order to render
the feedback surface.  Credentials for storage/repository providers belong in
the service deployment, not in public Sphinx configuration.

Where answers are kept
----------------------------------------------------------------------

The service says where answers go, never the page.  For a usual site the address of its repository is enough, and the names
follow from it:

.. code-block:: bash

   FEEDBACK_SITE=https://github.com/lab/course      # answers go to lab/course-feedback
   FEEDBACK_GITHUB_TOKEN=...                        # may open pull requests there, nothing else
   FEEDBACK_ALLOWED_SITE_IDS=course

Each answer becomes a pull request, and a person merges it.  So the pull requests of readers do not stand between those of
the people who write the site.

``FEEDBACK_STORAGE`` names another place in one word, and copies after a comma:

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - Place
     - Answers are kept in
   * - ``github``, ``gitlab``, ``bitbucket``
     - ``<owner>/<site>-feedback`` on this platform
   * - ``github:lab/answers``, ``gitlab:https://git.example.org/lab/answers``
     - this repository, also on a server of your own
   * - ``site@main:docs/_feedback/{channel}``
     - a folder in the repository of the site
   * - ``sqlite:/srv/feedback.sqlite3``, ``/srv/feedback``
     - a database, or a folder under Git, without any network
   * - ``https://ingest.example.org/v1/events``
     - another service, by a signed request
   * - ``github, gitlab``
     - ``lab/course-feedback``, and its copy ``lab/course-feedback-backup`` on GitLab

One service can take the answers of many sites: ``FEEDBACK_ROUTES_FILE`` gives each site and channel its own place.

Counters
----------------------------------------------------------------------

A build counts the merged answers in ``feedback_events_dir``.  Clone a repository of its own into it before the build, for
example on Read the Docs:

.. code-block:: yaml

   build:
     jobs:
       post_checkout:
         - git clone --depth 1 https://github.com/lab/course-feedback docs/_feedback

A page without an answer shows ``0``.  Without ``feedback_events_dir`` nothing is shown, because nothing is known.

Relationship to AI Assistant feedback
----------------------------------------------------------------------

This package owns generic page feedback.  Assistant-answer ratings and reviewed
Q&A contribution are separate workflows owned by
:doc:`../_sphinx_ai_assistant/index`; do not merge their consent or storage
semantics merely because both surfaces use feedback language.
