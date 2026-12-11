.. _spep_003:

========================================================
SPEP003: Pull-request and issue labeling from one policy
========================================================

:Status: Completed
:Type: Process
:Created: 2026-10-11

.. contents::
   :local:

Status
======

**Completed**. Records: ``maintenances/_repo/_maintenance/history/r31_labeling.md``
and ``ci15_pr_labeler.md``; PRs
`#1141 <https://github.com/scikit-plots/scikit-plots/pull/1141>`__.

Abstract
========

Labels come from one policy in ``pyproject.toml``
(``[tool.scikitplot.maintenance.labeler]``) and the release-note owners.
``tools/maint_tools/generate_pr_labeler.py`` generates the module and title
rules and checks every rule against the real semantics of the labeling actions.
The labeling workflow runs on ``workflow_run``, never on
``pull_request_target``.

Detailed description
====================

**Real cases.**

- 20 of 45 packages had no label, a ``documentation`` rule matched almost every
  pull request, and three title vocabularies gave one prefix two labels (``DOC``
  even matched inside ``DOCKER``).
- From 2026-12-02 GitHub blocks ``pull_request_target`` by default in public
  repositories. Every labeler run failed at startup, silently, for nine days:
  no labels, including the title labels ``36 - Build`` and ``14 - Release``
  that start wheel builds.

**Design.**

- ``.github/labeler-by-module.yml`` and ``.github/labeler-issue.yml`` are
  generated; ``.github/labeler.yml`` is curated and linted (glob subset equal
  to minimatch, negated globs refused where they would match everything).
- ``generate_pr_labeler.py explain --title "BUG: ..." <paths>`` shows which
  labels a change gets, before pushing.
- Two workflows: ``pr_labeler_trigger.yml`` (``pull_request``, no
  permissions) marks the event; ``pr_labeler.yml`` (``workflow_run``, default
  branch, write token) finds the pull request through the API from the run's
  head repository, branch and commit, and never runs its code.
  ``.github/scripts/pr_labeler.cjs N`` previews it read-only.

Implementation
==============

Generator, policy, curated rules and CI gate ``pr_check_labeler.yml`` (round
31); ``workflow_run`` labeler, idempotent reviewer checklist, and the wiring
check in ``generate_pr_labeler.py check`` (PR 1141).

Backward compatibility
======================

Label names stay; first-time contributors' pull requests are still labelled at
once (``workflow_run`` type ``requested``). A pull request with no description
gets no title label (a limit of ``github/issue-labeler`` v3.5; the run warns).

Alternatives
============

- *Allow* ``pull_request_target`` *again with an Actions policy*: reopens the
  trigger GitHub closed for security; left to the maintainer.
- *Hand-maintained rules*: they drifted (the starting point of this SPEP).
