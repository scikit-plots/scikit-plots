.. _spep_002:

===============================================================
SPEP002: Partial distributions of one package (``libs/<name>``)
===============================================================

:Status: Completed
:Type: Standards Track
:Created: 2026-10-06

.. contents::
   :local:

Status
======

**Completed**. Records:
``maintenances/_repo/_maintenance/history/partial_distributions.md`` and rounds
2-8 in the same folder.

Abstract
========

Focused parts of the one ``scikitplot`` import package are published as small
distributions (``scikit-plots-skinny``, ``-rank-bm25``, ``-corpus``,
``-annoy``, ``-mcp``, ``-cleanprompt``, ``-cython``, ``-mlflow``, ...), in the
manner of ``mlflow-skinny``. They install alone or in any combination and form
one coherent package.

Detailed description
====================

**Real case.** A user who only needs BM25 ranking (``scikitplot.rank_bm25``)
had to install ``scikit-plots``: a compiler toolchain for its extensions and
heavy dependencies (matplotlib, scikit-learn, ...). Now:

.. code-block:: bash

   pip install scikit-plots-rank-bm25        # pure Python, no compiler
   python -c "import scikitplot.rank_bm25"
   scikitplot doctor                         # says which parts are installed

**Rules that make any combination safe.**

- *One owner per file*: ``scikitplot/_distributions.py`` maps every shipped
  path to exactly one distribution. ``scikit-plots-skinny`` (core) owns the
  root ``__init__.py``, ``_cli`` and ``logging``; every other part owns only
  its subtree and requires the core. No file is in two wheels, so uninstalling
  one part never breaks another.
- *One source tree*: ``libs/<name>/setup.py`` copies the owned files in for the
  build and removes them when the build ends (copy, not symlink: Windows
  without Developer Mode, and sdists).
- *Generated metadata*: ``python -m libs._tools`` writes each
  ``pyproject.toml``, ``setup.py``, ``MANIFEST.in`` and README from the
  ownership map and ``libs/_tools/registry.py``; ``check`` fails on drift.
- *Runtime awareness*: ``scikitplot._distributions.report()`` and
  ``scikitplot doctor`` report full / partial / source, the parts present,
  and the ``pip install`` that provides a missing one.

Implementation
==============

1. Ownership map and tests; root package and CLI that work without the full
   distribution (lazy NumPy, actionable errors).
2. ``libs/_tools``: staging, registry, generator, ``check``, ``build``,
   ``verify`` (build, install into clean environments, run each part's tests).
3. ``scikit-plots-annoy``, the one compiled part (setuptools; no CPU flags, see
   :ref:`spep_001`).
4. CI workflows ``ci_wheels_conda_libs.yml`` (Annoy wheels on every platform).

Measured (``libs._tools verify``, Linux): 3.8 120 passed, 3.10 191, 3.11 to
3.14 203 each, 0 failed; each part's own suite passes against its installed
wheel.

Backward compatibility
======================

``pip install scikit-plots`` is unchanged. The verification found and fixed real
defects on the way: ``import scikitplot`` imported NumPy and warned when the
compiled parts were absent; ``scikitplot.annoy`` could not be imported on
Python 3.14 at all.

Alternatives
============

- *Optional extras only* (``scikit-plots[rank-bm25]``): still installs the whole
  package and its compiler requirement.
- *Separate import packages* (``scikitplot_rank_bm25``): breaks every existing
  ``import scikitplot.rank_bm25``.
- *Namespace packages*: no single owner of ``scikitplot/__init__.py``.
