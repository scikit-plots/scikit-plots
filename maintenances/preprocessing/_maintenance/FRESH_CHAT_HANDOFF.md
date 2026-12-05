# Fresh-chat handoff — `scikitplot.preprocessing`

Read `MAINTAINING.md`, `STATE.json`, `FAMILY.md`, and `VERIFICATION.md`, then run:

```sh
python -B maintenances/preprocessing/_maintenance/check_trackers.py --json
python -B maintenances/preprocessing/_maintenance/review_subsystem.py --json
python -B -m pytest maintenances/preprocessing/_maintenance/tests -q -p no:cacheprovider
```

Expected state after 2026-12-05: **maintenance PASS / runtime PASS / release BLOCKED** (complete-package and platform matrix evidence only).

All review findings are resolved (`REVIEW.json` keeps them with `status: resolved`): PRE-DCE-001..005, PRE-GD-001/002, PRE-TEST-001, PRE-DOC-001.

The load-bearing design: `DummyCodeEncoder._build_cache()` is the single owner of the output layout, one `category -> output column` map per input feature, derived from `_default_to_infrequent_mappings` and `_drop_idx_after_grouping`. `_transform`, `get_feature_names_out` and `_decode_rows` (via `_compute_transformed_categories`) must all agree with it; the checker enforces this by AST and the randomized oracle in `tests/test_encoders_contract.py` enforces it by value.

Before changing the encoders, take an `encoder_snapshot.py` snapshot on `main` and on the branch (`--seeds 0,1,2`) and explain every difference. Do not repair feature identity by uniquifying label strings, and do not re-apply `drop` outside the layout.
