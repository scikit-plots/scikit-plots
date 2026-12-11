.. _spep_008:

=======================================================================
SPEP008: Typing-only imports under ``TYPE_CHECKING``, held by a ratchet
=======================================================================

:Status: Completed
:Type: Standards Track
:Created: 2026-12-05

.. contents::
   :local:

Status
======

**Completed** (the remaining files drain in batches). Records:
``maintenances/_repo/_maintenance/history/ruff_ratchet_typing.md``; PRs 1099,
1101, 1104 and later batches; engineering Rule 175.

Abstract
========

A name needed only by type checkers is imported under ``if TYPE_CHECKING:``,
unquoted, with built-in generics and ``from __future__ import annotations``.
Ruff's ``TC001``-``TC005``, ``TC008``, ``TC010`` and ``I002`` enforce it; a
generated ratchet list in ``.ruff.toml`` exempts only the files not converted
yet, and the list may only shrink.

Detailed description
====================

**Real case.** A type alias built at import for checkers only
(``numpy.typing.NDArray``, NumPy 1.21) broke ``scikitplot.corpus`` on NumPy
1.20 (PR 1098). Nothing at run time needed it.

**Why a ratchet.** On main, ``TC001``-``TC003`` reported 183 findings in 122
files and 33 modules lacked the future import. Fixing all at once is a large,
risky change (a moved import breaks code that reads annotations at run time:
pydantic, FastMCP, ``singledispatch``). The ratchet holds every other file to
the rule now and lets areas be converted one reviewed batch at a time.

**Design.** ``tools/maint_tools/ruff_ratchet.py`` (``check``, ``write``;
``write`` never adds a file without ``--allow-new``), run in CI by
``pr_check_sweep_static.yml``. Modules whose annotations are read at run time
(``mcp/_server.py``, ``corpus/_adapters.py``,
``experimental/_doremi/composer.py``) are exempt by name, with the reason.

Implementation
==============

Rules and ratchet (PR 1099, 154 files listed); batch 1 (21 files, 154 -> 133),
batch 2 cleanprompt (25 files, 133 -> 108), ... Each batch runs the touched
areas' suites on the NumPy-floor lanes (:ref:`spep_006`).

Backward compatibility
======================

None at run time; import time drops where typing-only imports were heavy.

Alternatives
============

- *Quoted annotations* (``TC006``/``TC007`` fixes): rejected by the maintainer;
  unquoted annotations with the future import read the same.
- *Fix everything at once*: see "Why a ratchet".
