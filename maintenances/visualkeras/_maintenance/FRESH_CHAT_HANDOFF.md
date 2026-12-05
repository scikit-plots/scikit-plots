# Fresh-chat handoff

Start with `STATE.json`, then run `check_trackers.py --json`, `review_subsystem.py --json`, and the maintenance tests. Maintenance and runtime pass; every VKR finding is fixed (PR 1114), and the maintenance tests plant each one back into a copy to prove the checker still catches it.

The tests need Keras or TensorFlow and aggdraw. A Keras-only session (for example Keras 3 with `KERAS_BACKEND=jax`) skips the TensorFlow variants; a TensorFlow session runs them all. Still unavailable: the complete installed package (root image-save/display integration) and the platform matrix.

Do not edit TensorFlow/Keras internals or root PIL utilities from this domain. Any change to framework traversal must be tested with standalone Keras and TensorFlow separately where available.
