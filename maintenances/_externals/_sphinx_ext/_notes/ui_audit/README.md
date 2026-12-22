# Audits of the user interface

One file for each audited area: which commit was tested, every control, and what happened. The
defects themselves are ledger notes under `upcoming_changes/`; the rows here point to them.

- **Audit an area:** follow `.claude/ui-audit-prompt.md`. It works for any chat, account or person.
- **What is free?** `python tools/maint_tools/ui_audit.py next --github --slot 1`
- **How far are we?** `python tools/maint_tools/ui_audit.py next --github --json`
- **Add or split an area:** edit `tools/maint_tools/docs_stack_ui_data/areas.json`, then run
  `python tools/maint_tools/ui_audit.py guide`.

A record is replaced by the next audit of its area, never extended. A row that names a note which no
longer exists was repaired after the audit.
