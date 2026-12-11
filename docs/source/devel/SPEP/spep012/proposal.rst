.. _spep_012:

====================================================
SPEP012: Maintenance areas and work records by plane
====================================================

:Status: Completed
:Type: Process
:Created: 2026-10-17

.. contents::
   :local:

Status
======

**Completed** (increment 4R). Records: ``maintenances/_repo/todo/todo.md``
(increment 4R), ``maintenances/_repo/MAINTAINING.md``,
``maintenances/MAINTAINING.md``.

Abstract
========

Work records live with the part of the repository they concern. Each
maintenance area ``maintenances/<area>/`` keeps its active tasks
(``todo/todo.md``, within a line budget), its archived history
(``_maintenance/history/``), its evidence (``EVIDENCE.json`` bound to an input
digest of the code) and its tracker. Engineering rules live in one indexed
skill. Checkers in CI hold all of it.

Detailed description
====================

**Real case.** ``tasks/todo.md`` had grown to 197 KB (2,989 lines, 31
sections) and ``tasks/lessons.md`` to 108 KB (123 rules). Every work session
read both whole, and most of it was history or concerned one area.

**Design.**

- Move each record to the area owning most of what it changed; archive
  completed rounds verbatim. ``tasks/`` first kept only a router README and
  was later retired: the checker fails if anything reappears there (or in the
  other retired locations), and ``maintenances/README.md`` says where each old
  name's records live now.
- ``maintenances/_repo/_maintenance/tools/check_records.py`` (CI:
  ``pr_check_records.yml``): rule headings strict and numbered once, indexes
  current, archived parts unchanged (hash-checked), links resolving, active
  ``todo.md`` files within budget (400 lines).
- ``tools/maint_tools/area_evidence.py check``: every live area's evidence is
  current for its code; ``refresh`` re-binds it after a reviewed change, never
  by editing hashes by hand.

Implementation
==============

Two commits: a pure move proved lossless (``check_records.py --prove``
rebuilds the three source files byte for byte), then routing, edits and the
checker; two independent reviews (13 and 6 findings, each fixed with a test).
The area checkers' output was byte-identical before and after.

Backward compatibility
======================

None for users. Contributors find records under ``maintenances/``;
instructions that still name ``tasks/todo.md`` or ``tasks/lessons.md`` mean
the owning area's ``todo/todo.md`` and the engineering rules
(``maintenances/README.md``).

Alternatives
============

- *One growing file*: the starting point.
- *An external tracker only*: evidence and records must travel with the code
  they describe, and be checked in CI with it.
