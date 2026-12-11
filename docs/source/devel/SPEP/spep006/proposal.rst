.. _spep_006:

==================================================================
SPEP006: NumPy-floor lanes: the oldest and newest NumPy per Python
==================================================================

:Status: Completed
:Type: Process
:Created: 2026-12-05

.. contents::
   :local:

Status
======

**Completed**. Records: ``maintenances/_repo/_maintenance/history/numpy_floor_lanes.md``;
PRs 1095, 1100, 1102; engineering Rule 174.

Abstract
========

Code runs on the oldest NumPy each supported Python can install and on the
newest. A static gate refuses NumPy names newer than the floor (or removed
ones) without a guard; CI lanes run the submodules' tests on each Python with
its oldest NumPy.

Detailed description
====================

**Real cases** found by running the lanes by hand across 3.8 to 3.14, each
fixed in its own pull request:

- ``numpy.typing.NDArray`` built at import in ``corpus`` failed on NumPy 1.20
  (PR 1098);
- a bare ``%`` in an argparse help text failed on Python 3.14 (PR 1097);
- ``get_entry_points`` returned a different shape on 3.8/3.9 and 3.12+ (PR 1096).

**Design.**

- ``tools/maint_tools/numpy_floor_lanes.json``: one lane per Python (3.8 with
  NumPy 1.20.0 to 3.15 with 2.5.2), the submodules run and those left out, each
  exception with its reason.
- ``submodule_check.py lanes --plan`` fails when a submodule with tests is
  neither run nor left out; ``--run`` refuses an interpreter or NumPy other
  than the lane's.
- ``sweep_static.py`` categories ``numpy-floor-name`` and
  ``numpy-removed-name`` (guards: ``hasattr``, ``try``/``except
  AttributeError``, version tests) held at zero in CI.

Implementation
==============

``pr_check_numpy_floor.yml`` builds the matrix from the lane file; each lane
installs with ``--only-binary :all:`` and runs. 0 failures on every lane; the
lane runner for 3.8/3.9 is ``ubuntu-24.04`` (``setup-python`` has no 3.8 on
Ubuntu 26.04).

Backward compatibility
======================

None; it holds the declared floors to what is tested.

Alternatives
============

- *Test only the newest NumPy*: the three defects above shipped that way.
- *Raise the NumPy floor*: drops users on older Pythons whose newest NumPy is
  older; the lanes keep the floor honest instead.
