# Live preprocessing maintenance

Current authority is `MAINTENANCE.json`, `REVIEW.json`, `STATE.json`, `EVIDENCE.json`, and the executable contract/tests. No inherited preprocessing maintenance scaffold existed before this campaign.

## Tools

### `tools/encoder_snapshot.py`

Runs a fixed list of `DummyCodeEncoder` cases (categories, output, feature
names, or the error type and message, and warnings) and compares two
snapshots: one with the tree before a change, one after. With `--seeds`
each case also runs under several `PYTHONHASHSEED` values, and a case whose
outcome follows the seed is reported as unstable. Use it for any change under
the encoders: `_encoders.py`, `scikitplot.utils._encode`, a scikit-learn
upgrade.

```sh
PYTHONPATH=<tree before> python -B tools/encoder_snapshot.py snapshot --out before.json --seeds 0,1,2,3
PYTHONPATH=<tree after>  python -B tools/encoder_snapshot.py snapshot --out after.json  --seeds 0,1,2,3
python -B tools/encoder_snapshot.py compare before.json after.json [--json]
python -B tests/test_encoder_snapshot.py    # no build needed
```
