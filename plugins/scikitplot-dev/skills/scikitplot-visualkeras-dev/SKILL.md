---
name: scikitplot-visualkeras-dev
description: Maintain scikitplot.visualkeras architecture visualization; protect Keras/TensorFlow graph traversal, graph/layered rendering semantics, optional drawing dependencies, truncation/output-shape correctness, tests, and release evidence.
metadata:
  scikitplot-mirror: "visualkeras"
---

# `scikitplot.visualkeras` maintainer

Work from the wide checkout containing `scikitplot/`, `maintenances/`, and `plugins/scikitplot-dev/skills/`. This skill owns `scikitplot.visualkeras`, not TensorFlow, Keras, Pillow, aggdraw, matplotlib, root PIL/save infrastructure, or upstream `visualkeras`.

## Read and run first

Read, in order, `maintenances/visualkeras/MAINTAINING.md`, `_maintenance/FRESH_CHAT_HANDOFF.md`, `_maintenance/STATE.json`, `_maintenance/FAMILY.md`, and `_maintenance/VERIFICATION.md`. Then run `python -B maintenances/visualkeras/_maintenance/check_trackers.py --json`, `python -B maintenances/visualkeras/_maintenance/review_subsystem.py --json`, and `python -B -m pytest maintenances/visualkeras/_maintenance/tests -q -p no:cacheprovider`.

## Keep graph and layered renderers separate

`graph_view` is a DAG/node renderer driven by adjacency and hierarchy utilities. `layered_view` is a sequential/volumetric renderer driven by layer shapes, spacing, labels, and legends. A green layered image does not bless graph output-node handling, and a green graph image does not prove legend/text behavior. Add focused regressions to the owning renderer.

## Normalize model shapes before rendering

Keras exposes a single-output `model.output_shape` as one tuple, while multi-output models expose a sequence of shapes. Any code iterating `model.outputs` must normalize this distinction first. `VKR-GRAPH-001` (fixed in PR 1114) was `graph_view(..., inout_as_tensor=False)` indexing the single-output tuple and passing `None` into `self_multiply`. `_output_shapes(model)` now takes each output's own `shape` from `model.outputs`. Keep tests for single/multi-output, scalar/vector/image outputs, and unknown batch dimensions.

## Ellipsis means real truncation

Never render an ellipsis just because a loop index happens to equal `ellipsize_after - 2`. Ellipsis is semantic: it means units were omitted. `VKR-GRAPH-002` (fixed in PR 1114) drew ellipsis nodes in 9- and 10-unit layers at threshold 10; the ellipsis is now placed only when `units > ellipsize_after`, and `ellipsize_after` must be an int of at least 1. Test below-threshold, exactly-threshold, threshold+1, and large layers; verify node counts and connector behavior as well as image creation.

## Optional framework failure must be explicit

Importing `scikitplot.visualkeras` should remain lightweight; TensorFlow/Keras should be required only for model/layer operations that need them. But public `SpacingDummyLayer` must not warn and then crash with an unrelated `TypeError`. If no supported `Layer` can be imported, raise a clear `ImportError` or project dependency exception before dynamic subclass creation; `VKR-OPT-001` (fixed in PR 1114) was that `TypeError`. Keep standalone Keras and TensorFlow lanes separate because their internal node/module layouts differ across versions.

## Do not trust framework internals blindly

`get_incoming_layers`, `get_outgoing_layers`, model `_layers`, node `parent_nodes`, `_keras_history`, and output-name behavior are compatibility seams, not stable public APIs. Test representative functional, sequential, nested, multi-input, and multi-output models. Record exact Keras/TensorFlow versions and Keras backend. Avoid broad exception swallowing in compatibility tests because it can convert a broken traversal into a green test.

## Deprecations must identify caller action

A deprecated parameter should not warn on every default call merely because its historical default is nonzero. `VKR-LAY-001` (fixed in PR 1114) did exactly that for `legend_text_spacing_offset`; its default is now `None` and only an explicit value warns. Test logging/warnings for both omission and explicit use.

## Keep rendering dependency evidence honest

Pillow, aggdraw, matplotlib display behavior, and the root `save_image_pil_decorator` are separate integration owners. A fake aggdraw adapter is useful to exercise VisualKeras layout/control flow in a partial checkout, but it is never release evidence for real aggdraw. Test real `aggdraw.Draw`, pens/brushes, image modes, file saving, overwrite/timestamp behavior, matplotlib conversion, and OS-viewer flags in a complete package.

## Framework test matrices must honor availability

The test suite states that TensorFlow **or** Keras is enough. `VKR-TEST-001` (fixed in PR 1114) scheduled TensorFlow fixtures unconditionally (27 passed / 20 setup errors with Keras only). Backend ids now go through `_backend_params` in `conftest.py`, which marks an id skipped when its library is missing; TensorFlow-only internal tests skip cleanly and standalone Keras tests still run. Never put a `test_` function in `conftest.py`: pytest does not collect it.

## Test semantics, not only returned images

For graph rendering, assert hierarchy, output dummy-node connections, true unit/ellipsis counts, connector counts, dimensions, colors, and single/multi-output behavior. For layered rendering, assert shape-to-box scaling, ignore lists, spacing dummy behavior, text placement, legend dimensions, one-dimensional orientation, reversed/funnel behavior, and warnings. Utility tests should cover color parsing, alpha behavior, image concatenation/layout, and drawing primitives.

## Public API and copied-upstream provenance

The package exports `graph_view`, `layered_view`, and `SpacingDummyLayer` and records upstream visualkeras provenance/version/hash. Do not let copied-upstream history become an excuse to preserve local integration bugs. Local wrappers, lazy imports, decorators, and compatibility changes are project-owned once shipped here. If upstream code is refreshed, review all local deltas explicitly.

## Evidence ladder

Keep these levels distinct: static/mutation contract; pure utilities; Keras-only isolation harness; negative semantic probes; complete-project real-aggdraw lane; TensorFlow lane; standalone-Keras/version/backend matrix; platform/save-display matrix. `VKR-GRAPH-001`, `VKR-GRAPH-002`, `VKR-OPT-001`, `VKR-LAY-001` and `VKR-TEST-001` are fixed (PR 1114). Release stays blocked while complete-package rendering and platform evidence are unavailable.

## Plane separation

Runtime files under `scikitplot/visualkeras` must never import `maintenances` or `skills`. Maintenance tools inspect syntax/text and metadata rather than importing VisualKeras, so the maintenance layer remains usable when Keras, TensorFlow, Pillow, aggdraw, or root package helpers are broken or unavailable.

## Model matrix before and after every change

`maintenances/visualkeras/_maintenance/tools/probe_models.py --root STANDIN` renders 15 models (one Dense layer to 200 layers and a 5000-unit layer; unknown dimensions; several, dict and shared-terminal outputs; shared, nested and cross-model reused layers; spacing layers; a layer with several outputs) with 7 view settings, on whichever Keras is installed. Run it on Keras (for example `KERAS_BACKEND=jax`) and on TensorFlow, before and after a change; a new failure blocks the change. Shapes are read through `primary_output_shape(layer)` only; graph connectivity comes from `model_to_adj_matrix`, which keeps a reused layer's other models out; styles go through `style_for`, which follows the class hierarchy and never writes to the caller's `color_map`.
