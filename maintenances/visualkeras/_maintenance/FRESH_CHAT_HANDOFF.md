# Fresh-chat handoff

Start with `STATE.json`, then run `check_trackers.py --json`, `review_subsystem.py --json`, and the maintenance tests. Maintenance and runtime pass.

`scikitplot.visualkeras` is a facade over upstream visualkeras 0.3.0, vendored in `scikitplot/externals/_visualkeras` by `make visualkeras` (PR 1116). scikit-plots' changes are the patches in `tools/submodules/patches/visualkeras/` (VKR-PATCH-001..004), each with a test that fails without it. To follow upstream, change the Makefile's `--repo-ref`, re-run the target, and rerun the tests on Keras and TensorFlow and the model matrix.

The tests need Keras or TensorFlow and aggdraw. A Keras-only session (for example Keras 3 with `KERAS_BACKEND=jax`) skips the TensorFlow variants. Still unavailable: the complete installed package and the platform matrix.
