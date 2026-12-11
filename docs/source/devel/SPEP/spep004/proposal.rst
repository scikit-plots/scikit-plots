.. _spep_004:

==================================================================
SPEP004: Vendored copies that are locked, patched and reproducible
==================================================================

:Status: Completed
:Type: Process
:Created: 2026-12-04

.. contents::
   :local:

Status
======

**Completed**. Records: ``maintenances/_repo/_maintenance/history/vendored_copies.md``,
``vendored_numcpp.md``; PRs 1087, 1088, 1089, 1092, and
:ref:`spep_001`'s ``make cpu``.

Abstract
========

Every vendored folder (array-api-compat, array-api-extra, NumCpp, seaborn,
astropy, NumPy's ``meson_cpu`` and CPU detection, ...) is produced by one
``tools/Makefile`` target from one pinned upstream commit, plus scikit-plots'
patches, and carries a ``vendor.lock.json`` whose tree hash
``verify_vendor.py`` checks. ``vendor_check.py repro TARGET`` proves that the
target gives back the committed tree.

Detailed description
====================

**Real case.** On main ``a812e89`` every lock failed verification, for two
reasons: the hash embedded the absolute folder it was made in (so it matched
only on one machine), and several copies had been edited after locking
(whitespace hooks, line endings, hand edits). NumCpp ships CRLF files (182 in
2.18.0) while git stores LF, so its lock could never verify. Nobody could tell
an upstream file from a local change.

**Design.**

- ``vendor_repo.sh`` clones the pinned commit, copies the chosen paths,
  normalizes line endings (``-L``) and writes the lock (portable
  ``sha256-tree-v1``).
- ``vendor_check.py``: ``tidy`` (the repository's text rules), ``patch``
  (``tools/submodules/patches/<name>/*.patch``), ``repro`` (rebuild and
  compare), ``upstream`` (pinned against upstream), ``floor`` (parse on the
  Python floor).
- A test reverse-applies every committed patch on its vendored folder, so a
  patch and its folder cannot drift apart.

Implementation
==============

``vendor_check.py`` and its tests (PR 1087); array-api-compat 1.16,
array-api-extra 0.11.5, NumCpp 2.18.0, each upgrade one pull request with
stand-in and full-build test evidence.

Backward compatibility
======================

None for users. Contributors change a vendored file only through its target
and a patch; a direct edit fails ``verify_vendor.py``.

Alternatives
============

- *Git submodules*: no place for local patches, and sdists need the files.
- *Depending on the upstream packages*: several are private copies on purpose
  (array-api-compat inside scikit-learn's own layout, NumPy's C sources).
