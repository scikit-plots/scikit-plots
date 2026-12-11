.. _spep_010:

====================================================================
SPEP010: Annoy's C++ module: generated assets, table-driven dispatch
====================================================================

:Status: Discussion
:Type: Standards Track
:Created: 2026-12-03

.. contents::
   :local:

Status
======

**Discussion**: designed, not implemented. Record:
``maintenances/annoy/_maintenance/history/CY015_ANNOYMODULE_DESIGN.md``
(review item CY-015). Reviewers' comments belong here.

Abstract
========

Bring ``scikitplot/cexternals/_annoy/src/annoymodule.cc`` to the standard of the
Cython side (``annoy/_annoy/annoylib.pyx.in``): one source for the HTML
representation's CSS/JS, generated into C++ at build time; one table of
metrics from which the factory, the parser and the representation are
generated; and a way to ask the module its version and capabilities.

Detailed description
====================

**Current state (2026-12).** ``annoymodule.cc`` is 11,547 lines.

- The HTML representation's CSS/JS lives as a C++ string fallback in the
  module (``kAnnoyReprCssFallback``); the original text files are kept only in
  ``maintenances/cexternals/_annoy/_backup/_repr_html/``. Changing the look of
  ``Annoy`` in a notebook means editing C++ string literals and recompiling the
  whole module.
- Metric dispatch is hand-written: ``switch (self->metric_id)`` and about 72
  metric references; adding a metric means editing them all. The Cython side
  adds a metric or dtype with one row of a table.
- Nothing reports the module's build version or the metric/dtype matrix it was
  compiled with.

**Proposal.**

1. ``estimator.css``, ``params.css``, ``estimator.js`` are the only source; a
   small generator writes ``annoy_repr_assets.gen.cc`` through a Meson
   ``custom_target``; a test checks the generated blob against the files.
2. An X-macro table, for example
   ``X(ANGULAR, "angular", Angular) X(EUCLIDEAN, "euclidean", Euclidean) ...``,
   from which the switch, the name parser and the representation are expanded.
3. Module attributes for version and capabilities, matching the Cython side's
   ``supported_dtypes()``.

Implementation
==============

Not started. Suggested order: (1) assets, which touch no algorithm; (2) the
metric table, checked by the existing metric-alias and doc-parity tests;
(3) introspection. Each step is one pull request with the full ``_annoy`` ring
of tests.

Backward compatibility
======================

None intended: the same metrics, names and representation, generated instead of
hand-written.

Alternatives
============

- *Leave it*: every change to metrics or the representation stays a hand edit
  in many places of an 11,547-line file.
- *Drop the C++ module for the Cython one*: both modules ship in
  ``scikit-plots`` and ``scikit-plots-annoy`` and have users; removing one is a
  separate deprecation decision.
