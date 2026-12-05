# Verification

Evidence ladder:

1. Static contract + mutation suite (facade, vendor lock, patches, test matrix).
2. Re-vendor from scratch (`make visualkeras`): the tree must be reproduced byte for byte.
3. Focused tests with real aggdraw on Keras (for example `KERAS_BACKEND=jax`) and on TensorFlow, plus the same tests on unpatched upstream: each patch must have a test that fails without it.
4. Model matrix (`tools/probe_models.py`) on both backends: every case renders or is refused as `EXPECTED_ERRORS` says.
5. Python floor: the copy parses and imports on the oldest supported Python.
6. Gallery examples run.
7. Complete installed package and platform matrix (not yet run).
