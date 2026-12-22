# UI and UX audits

Apply whenever you are asked to check, review or audit what a reader sees or
presses: a button, a page, a sheet, a menu, a message of the proxy.

1. Follow `.claude/ui-audit-prompt.md`; take the area from
   `python tools/maint_tools/ui_audit.py next --github --slot K`, never from a
   chat's list, and claim it with a draft pull request `UI audit: <area>`.
2. Use it in a real browser on every site that has it. Reading the code, or
   one happy path, is not an audit.
3. Every defect was seen twice, has one ledger note under `upcoming_changes/`
   for its cause, and a case in `docs_stack_ui_data/cases/<area>.json`
   that shows it.
   Search first: a known defect gets new evidence, never a second note.
4. Leave `maintenances/_externals/_sphinx_ext/_notes/ui_audit/<area>.md`,
   also when nothing was found. "ok" is only for what you used.
5. An audit changes no product code; the repair is a pull request of its own
   that takes the note (`parallel-sessions.md`).
