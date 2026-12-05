# Maintaining `scikitplot.visualkeras`

This domain owns the `scikitplot.visualkeras` facade, the vendoring recipe (`tools/Makefile`, target `visualkeras`), scikit-plots' patches to the vendored copy (`tools/submodules/patches/visualkeras/`, one per upstream file or a folder of numbered parts), focused tests and the model-matrix probe. It does not own upstream visualkeras's design, TensorFlow/Keras internals, Pillow or aggdraw.

Read `MAINTENANCE.json` in the documented order, then run the contract checker, subsystem reviewer, and maintenance regression suite. Change the vendored code only through a patch with a failing-first test; refresh it only with `make visualkeras`. Release stays blocked until complete-package and platform evidence exist.
