.. _spep_007:

=============================================================
SPEP007: No standard-library name newer than the Python floor
=============================================================

:Status: Completed
:Type: Process
:Created: 2026-12-05

.. contents::
   :local:

Status
======

**Completed**. Records: ``maintenances/_repo/_maintenance/history/floor_stdlib_names.md``;
PR 1090.

Abstract
========

A module must import on every Python its distribution declares. Names the
standard library gained later (``typing.Self`` in 3.11, ``tomllib`` in 3.11,
...) are allowed only where they cannot run at import on an older Python: under
``TYPE_CHECKING``, in a ``try`` that catches ``ImportError``, inside a
function, or behind a ``sys.version_info`` gate.

Detailed description
====================

**Real case.** On Python 3.10, ``scikitplot.utils`` did not import:
``utils/_time.py`` imported ``typing.Self`` (3.11) at module level. Every module
that imported ``scikitplot.utils`` failed with it, although no test on the
project's newest Python could see the problem.

.. code-block:: python

   from __future__ import annotations
   from typing import TYPE_CHECKING

   if TYPE_CHECKING:            # never executed at run time
       from typing import Self

**Design.** ``tools/maint_tools/sweep_static.py`` category
``floor-stdlib-name``: a table ``STDLIB_SINCE`` (module -> name -> version),
extendable with ``--stdlib-since FILE.json``; the guards above are recognised,
so a correct import is never a finding. CI runs it with ``--floor 3.10
--fail-on floor-stdlib-name``.

Implementation
==============

The category and its tests (3.8 and 3.13; 7 of 7 mutations caught); the seven
places it found, fixed; imports of the fixed modules verified on 3.8, 3.9 and
3.10.

Backward compatibility
======================

None. Distributions that need a newer Python declare it
(``Requires-Python``); the gate uses the floor CI enforces.

Alternatives
============

- *Only test on old Pythons*: needed too (:ref:`spep_006`), but the static
  gate catches a new name in a pull request before any lane runs.
- *Raise the floor*: a decision per distribution, not a fix for an accidental
  import.
