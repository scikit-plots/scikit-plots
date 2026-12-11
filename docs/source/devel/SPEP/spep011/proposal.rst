.. _spep_011:

==========================================================
SPEP011: Page feedback for any Sphinx site and any storage
==========================================================

:Status: Completed
:Type: Standards Track
:Created: 2026-10-10

.. contents::
   :local:

Status
======

**Completed**. Records:
``maintenances/_externals/_sphinx_ext/_sphinx_feedback/_maintenance/history/``
``r29_page_feedback.md``, ``r29b_feedback_storage.md``, ``r30_feedback_forges.md``.

Abstract
========

The ``_sphinx_feedback`` extension ("Was this page helpful?") works on any
Sphinx site, with or without the AI assistant, and stores feedback where the
site chooses: local files, git, GitHub (including Enterprise), GitLab,
Bitbucket Cloud, a signed webhook, Cloudflare D1, or a custom store.

Detailed description
====================

**Real case.** Feedback worked on the learning site but not on the library
documentation (https://scikit-plots.github.io/dev/). Two causes, both
reproduced: the build loaded the one packaged feedback snapshot, whose
``site_id`` was the learning site's, and failed at ``config-inited``; and the
proxy's default ``FEEDBACK_ALLOWED_SITE_IDS`` accepted only the learning site
(``422 site_not_allowed``). CORS was not the cause.

**Design.**

- Each site sets ``feedback_site_id`` and may point ``feedback_aggregate_file``
  at its own snapshot (a path inside the site's ``confdir``; ``..``, schemes and
  symlink escapes refused). Another site's packaged snapshot fails closed.
- Endpoint policy ``strict`` / ``private-network`` / ``any`` for intranet
  deployments.
- Storage providers share one forge engine; ``check-provider`` verifies a
  configuration with zero writes.
- ``_sphinx_feedback/_example_conf.py`` lists every option with its default.

Implementation
==============

Round 29 (any site), 29b (endpoint policy, providers, logging, CLI, Cloudflare
Worker), 30 (forge engine, GitLab, Bitbucket, option validation, a test-module
name collision that broke CI shards and its gate
``check_test_module_names.py``).

Backward compatibility
======================

Existing sites keep their configuration; the proxy accepts both scikit-plots
sites by default and refuses others.

Alternatives
============

- *A hosted feedback service*: an external dependency and privacy review for
  every site; providers keep the data where the site already keeps code.
- *One snapshot for all sites*: the root cause of the real case.
