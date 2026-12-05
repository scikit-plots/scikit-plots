---
name: scikitplot-visualkeras-dev
description: Maintain scikitplot.visualkeras, the facade over vendored upstream visualkeras; refresh the vendored copy with make visualkeras, keep scikit-plots' changes as per-file patches, and protect rendering semantics, tests and release evidence.
metadata:
  scikitplot-mirror: "visualkeras"
---

# `scikitplot.visualkeras` maintainer

Work from the wide checkout containing `scikitplot/`, `maintenances/`, and `plugins/scikitplot-dev/skills/`. This skill owns the `scikitplot.visualkeras` facade, the vendoring recipe and scikit-plots' patches to the vendored copy; not TensorFlow, Keras, Pillow, aggdraw, matplotlib, or upstream `visualkeras`'s design.

## Vendored upstream, per-file patches

The drawing code is upstream visualkeras, vendored in `scikitplot/externals/_visualkeras/` by `make visualkeras` in `tools/`: fetch at the pinned commit (`--repo-ref`), rewrite imports with the AST-based `fix_submodule_import_v2.py` (it leaves docstrings alone and adds `from __future__ import annotations` for 3.8), apply `tools/submodules/patches/visualkeras/`, tidy, lock, verify. `scikitplot/visualkeras/__init__.py` only re-exports it; the checker refuses a function or class there.

Every scikit-plots change to upstream code is a patch: one file per upstream module (`graph.patch`), or a folder of numbered single-purpose parts for a module with several (`layered/01-legend-offset-warning.patch`, `layered/02-nothing-to-draw.patch`). `vendor_check.py patch` applies them in relative-path order; the checker reverses them last first on a copy to prove they are in the tree. Make a patch against the tree after the import rewrite and before `tidy` (a copy of the pinned upstream with `fix_submodule_import_v2.py` run on it), with `git diff --relative`, and add a test that fails without it. Each patch starts its change with a `scikit-plots patch:` comment saying what was wrong. Prefer upstream's own mechanisms (`_is_explicit`, `styles`) and report the defect upstream; drop the patch when an upstream release fixes it.

To move to a new upstream commit: change `--repo-ref`, run `make visualkeras`, fix or drop each patch that no longer applies, run the focused tests on Keras and TensorFlow and the model matrix (`probe_models.py`), and compare with the previous run.

## Read and run first

Read, in order, `maintenances/visualkeras/MAINTAINING.md`, `_maintenance/FRESH_CHAT_HANDOFF.md`, `_maintenance/STATE.json`, `_maintenance/FAMILY.md`, and `_maintenance/VERIFICATION.md`. Then run `python -B maintenances/visualkeras/_maintenance/check_trackers.py --json`, `python -B maintenances/visualkeras/_maintenance/review_subsystem.py --json`, and `python -B -m pytest maintenances/visualkeras/_maintenance/tests -q -p no:cacheprovider`.

## Keep graph and layered renderers separate

`graph_view` is a DAG/node renderer driven by adjacency and hierarchy utilities. `layered_view` is a sequential/volumetric renderer driven by layer shapes, spacing, labels, and legends. A green layered image does not bless graph output-node handling, and a green graph image does not prove legend/text behavior. Add focused regressions to the owning renderer.

## Normalize model shapes before rendering

Keras exposes a single-output `model.output_shape` as one tuple, while multi-output models expose a sequence of shapes. Any code iterating `model.outputs` must normalize this distinction first. `VKR-GRAPH-001` (fixed in PR 1114) was `graph_view(..., inout_as_tensor=False)` indexing the single-output tuple and passing `None` into `self_multiply`. `_output_shapes(model)` now takes each output's own `shape` from `model.outputs`. Keep tests for single/multi-output, scalar/vector/image outputs, and unknown batch dimensions.

## Ellipsis means real truncation

Never render an ellipsis just because a loop index happens to equal `ellipsize_after - 2`. Ellipsis is semantic: it means units were omitted. `VKR-GRAPH-002` (fixed in PR 1114) drew ellipsis nodes in 9- and 10-unit layers at threshold 10; the ellipsis is now placed only when `units > ellipsize_after`, and `ellipsize_after` must be an int of at least 1. Test below-threshold, exactly-threshold, threshold+1, and large layers; verify node counts and connector behavior as well as image creation.

## Optional framework failure must be explicit

Importing `scikitplot.visualkeras` imports Keras or TensorFlow when installed (upstream subclasses `Layer` at import; about the cost of importing Keras itself) and works without either: `SpacingDummyLayer` then has upstream's placeholder base. The package root still loads `visualkeras` lazily. Keep standalone Keras and TensorFlow lanes separate because their internal node/module layouts differ across versions.

## Do not trust framework internals blindly

`get_incoming_layers`, `get_outgoing_layers`, model `_layers`, node `parent_nodes`, `_keras_history`, and output-name behavior are compatibility seams, not stable public APIs. Test representative functional, sequential, nested, multi-input, and multi-output models. Record exact Keras/TensorFlow versions and Keras backend. Avoid broad exception swallowing in compatibility tests because it can convert a broken traversal into a green test.

## Deprecations must identify caller action

A deprecated parameter should not warn on every default call merely because its historical default is nonzero. Upstream does exactly that for `legend_text_spacing_offset`; patch `layered/01` makes only an explicit value warn, through upstream's `_is_explicit`. Test warnings for both omission and explicit use.

## Keep rendering dependency evidence honest

Pillow and aggdraw are required; the views return a PIL image and save with `to_file` (upstream's behavior; the old save/show decorator is gone). Test with real aggdraw, never a fake adapter, and keep the gallery examples running (they show each image with Matplotlib).

## Framework test matrices must honor availability

The test suite states that TensorFlow **or** Keras is enough. `VKR-TEST-001` (fixed in PR 1114) scheduled TensorFlow fixtures unconditionally (27 passed / 20 setup errors with Keras only). Backend ids now go through `_backend_params` in `conftest.py`, which marks an id skipped when its library is missing; TensorFlow-only internal tests skip cleanly and standalone Keras tests still run. Never put a `test_` function in `conftest.py`: pytest does not collect it.

## Test semantics, not only returned images

For graph rendering, assert hierarchy, output dummy-node connections, true unit/ellipsis counts, connector counts, dimensions, colors, and single/multi-output behavior. For layered rendering, assert shape-to-box scaling, ignore lists, spacing dummy behavior, text placement, legend dimensions, one-dimensional orientation, reversed/funnel behavior, and warnings. Utility tests should cover color parsing, alpha behavior, image concatenation/layout, and drawing primitives.

## Public API and copied-upstream provenance

The facade exports the views (`layered_view`, `graph_view`, `functional_view`, `lenet_view`, `show`), the options classes, the preset tables and `SpacingDummyLayer`; `MAINTENANCE.json` `public_names` records them and the checker compares `__all__` with it. `vendor.lock.json` records the commit and tree hash; a hand edit of the vendored copy fails the checker. Every API reference entry is in `docs/source/apis_reference.py` (Rule 172).

## Evidence ladder

Keep these levels distinct: static/mutation contract; pure utilities; Keras-only isolation harness; negative semantic probes; complete-project real-aggdraw lane; TensorFlow lane; standalone-Keras/version/backend matrix; platform/save-display matrix. The fork-era findings are fixed (PRs 1114, 1115) and the fork replaced by the vendored copy (PR 1116); four upstream defects are patched (`VKR-PATCH-001`..`004`). Release stays blocked while complete-package and platform evidence are unavailable.

## Plane separation

Runtime files under `scikitplot/visualkeras` must never import `maintenances` or `skills`. Maintenance tools inspect syntax/text and metadata rather than importing VisualKeras, so the maintenance layer remains usable when Keras, TensorFlow, Pillow, aggdraw, or root package helpers are broken or unavailable.

## Model matrix before and after every change

`maintenances/visualkeras/_maintenance/tools/probe_models.py --root STANDIN` renders 15 models (one Dense layer to 200 layers and a 5000-unit layer; unknown dimensions; several, dict and shared-terminal outputs; shared, nested and cross-model reused layers; spacing layers; a layer with several outputs) with 7 view settings, on whichever Keras is installed. Run it on Keras (for example `KERAS_BACKEND=jax`) and on TensorFlow, before and after a change; a new failure blocks the change. Shapes are read through `primary_output_shape(layer)` only; graph connectivity comes from `model_to_adj_matrix`, which keeps a reused layer's other models out; styles go through `style_for`, which follows the class hierarchy and never writes to the caller's `color_map`.
