# History

2026-09-12: first dedicated datasets maintenance campaign. No runtime files were changed.

2026-12-05: PR 1111 fixed DSET-ZIP-001, DSET-UPL-001, DSET-UPL-002, DSET-DB-001, DSET-CLI-001 and DSET-TEST-001 (DSET-TIPS-001 was already fixed). The runtime changed on purpose and the fingerprint was re-recorded. `check_contract.py --update` now records fingerprint drift on its own instead of refusing it, and reports the state after the write. Release stays BLOCKED until the optional-backend integration runs. The same PR added `remove_comment` to `clean_sql` and the SQL loaders (replacing `remove_inline_comments`) and made comment removal skip quoted text.
