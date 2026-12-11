.. _spep_005:

================================================================
SPEP005: Pinned environments, kept here and in scikit-plots-envs
================================================================

:Status: Completed
:Type: Process
:Created: 2026-12-06

.. contents::
   :local:

Status
======

**Completed**. Records: ``maintenances/_repo/_maintenance/history/pinned_environments.md``;
PRs 1133, 1136, 1137; repository
`scikit-plots-envs <https://github.com/scikit-plots/scikit-plots-envs>`__.

Abstract
========

Every pinned environment (uv and Pipenv, Python 3.8 to 3.15) can be
regenerated at any time from one policy file, ``docker/environments.json``.
``main`` keeps Python 3.11 to 3.15; ``scikit-plots-envs`` keeps all of them.

Detailed description
====================

**Real case.** Four version lists had drifted (two bash ``SUPPORTED`` arrays,
two workflow dropdowns: the Pipenv dropdown offered 3.8 and 3.9 and its bash
list refused them). On 3.8 and 3.9, pip's resolver walked back through
``myst-nb``, ``myst-parser`` and ``sphinx-gallery`` to 2019-2020 sdists that no
longer build, so Pipenv could not lock at all.

**Design.**

- ``docker/environments.json`` is the only list: ``all`` (3.8-3.15),
  ``main`` (kept here), ``default``, environment markers, per-version runners.
- ``tools/maint_tools/env_policy.py check`` fails when the policy, the
  workflow dropdowns and the committed folders disagree.
- ``.github/scripts/floors_from_uv_lock.py`` gives each direct requirement a
  lower bound (``>=``, never ``==``) from what uv resolved, so Pipenv on 3.8
  and 3.9 starts from versions that build.

Implementation
==============

Policy file, ``env_policy.py``, ``flatten_reqs.py --env-markers``,
``floors_from_uv_lock.py``, ``pipfile_from_reqs.py`` (Pipfile byte for byte as
``pipenv install -r`` wrote it). Measured: uv locks for 3.8 to 3.15 (262-272
packages each, ``uv lock --check`` passes); Pipenv locks for 3.8 and 3.9 with
the floors (without them 3.8 fails to lock).

Backward compatibility
======================

Python 3.8 to 3.10 locks moved to ``scikit-plots-envs`` (maintainer decision,
2026-12-11); ``py_version=full`` still produces them as artifacts here.

Alternatives
============

- *Keep every version in* ``main``: Dependabot cannot read a Pipfile for an
  end-of-life Python, and the tree grows with every release.
- *Exact pins in requirement files*: refused by the dependency policy; locks
  are the place for exact versions.
