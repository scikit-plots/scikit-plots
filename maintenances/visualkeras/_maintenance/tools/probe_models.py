#!/usr/bin/env python3
"""
Render every visualkeras view over a matrix of models and record what fails.

Why this exists
---------------
The focused tests use a few fixed models. Defects in this area come from the
model's structure: one output or several, a dict of outputs, a shared or
nested layer, an unknown dimension, a very deep or very wide network. This
tool builds one model of each kind with the Keras that is installed and
renders it with ``graph_view`` and ``layered_view`` under several option
sets, so a change can be compared against the same matrix before and after.

Usage
-----
::

    KERAS_BACKEND=jax python -B probe_models.py --root STANDIN [--json OUT]
        [--case NAME ...] [--list]

``--root`` is a directory holding a ``scikitplot`` package with
``visualkeras`` in it: a stand-in from ``tools/maint_tools/submodule_check.py
standin visualkeras DEST --with-auto``, or a checkout whose package imports.

Notes
-----
**User notes.** Exit status 0 when every combination renders or is refused
as :data:`EXPECTED_ERRORS` says it must be, 1 when any other fails, 2 for a usage error or when neither Keras nor TensorFlow imports. The
JSON report lists each ``case``/``view`` with ``ok``, the image size, the
render time in seconds, and for a failure the exception type and message.

**Developer notes.** Nothing is imported at import time: Keras and
``scikitplot`` are imported in :func:`main`, after ``--root`` is put first on
``sys.path``. Each model is built fresh for each view, so one view cannot
change what the next one sees. Times are wall-clock and only indicative.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path

logger = logging.getLogger("probe_models")

# Model builders: name -> function(keras) -> keras.Model. Each builds a fresh
# model; names describe the structural property the case exercises.


def _tiny(k):
    i = k.Input(shape=(4,))
    return k.Model(i, k.layers.Dense(3, name="out")(i))


def _cnn2d(k):
    return k.Sequential(
        [
            k.Input(shape=(16, 16, 3)),
            k.layers.Conv2D(8, 3, name="conv"),
            k.layers.MaxPooling2D(name="pool"),
            k.layers.Flatten(name="flat"),
            k.layers.Dense(10, name="dense"),
        ]
    )


def _rnn_unknown_time(k):
    i = k.Input(shape=(None, 8))
    x = k.layers.Conv1D(4, 3, padding="same", name="conv1d")(i)
    x = k.layers.LSTM(6, name="lstm")(x)
    return k.Model(i, k.layers.Dense(2, name="out")(x))


def _lstm_states(k):
    # A layer with several output tensors (sequence plus two states).
    i = k.Input(shape=(5, 3))
    seq, h, c = k.layers.LSTM(4, return_sequences=True, return_state=True, name="lstm")(i)
    x = k.layers.Concatenate(name="cat")([k.layers.Flatten(name="flat")(seq), h, c])
    return k.Model(i, k.layers.Dense(2, name="out")(x))


def _conv3d(k):
    i = k.Input(shape=(8, 8, 8, 1))
    x = k.layers.Conv3D(4, 3, name="conv3d")(i)
    x = k.layers.GlobalAveragePooling3D(name="gap3d")(x)
    return k.Model(i, k.layers.Dense(2, name="out")(x))


def _embedding(k):
    i = k.Input(shape=(None,), dtype="int32")
    x = k.layers.Embedding(100, 8, name="emb")(i)
    x = k.layers.GlobalAveragePooling1D(name="gap")(x)
    return k.Model(i, k.layers.Dense(1, name="out")(x))


def _unknown_spatial(k):
    i = k.Input(shape=(None, None, 3))
    x = k.layers.Conv2D(4, 3, name="conv")(i)
    x = k.layers.GlobalMaxPooling2D(name="gmp")(x)
    return k.Model(i, k.layers.Dense(2, name="out")(x))


def _multi_io(k):
    a = k.Input(shape=(4,), name="a")
    b = k.Input(shape=(6,), name="b")
    x = k.layers.Concatenate(name="cat")([a, b])
    x = k.layers.Dense(8, name="hidden")(x)
    return k.Model([a, b], [k.layers.Dense(1, name="y1")(x), k.layers.Dense(3, name="y2")(x)])


def _dict_outputs(k):
    i = k.Input(shape=(4,))
    x = k.layers.Dense(8, name="hidden")(i)
    return k.Model(i, {"score": k.layers.Dense(1, name="score")(x), "cls": k.layers.Dense(3, name="cls")(x)})


def _shared_layer(k):
    a = k.Input(shape=(4,), name="a")
    b = k.Input(shape=(4,), name="b")
    shared = k.layers.Dense(5, name="shared")
    x = k.layers.Add(name="add")([shared(a), shared(b)])
    return k.Model([a, b], k.layers.Dense(1, name="out")(x))


def _nested(k):
    inner = k.Sequential([k.Input(shape=(8,)), k.layers.Dense(4, name="inner_a"), k.layers.Dense(4, name="inner_b")], name="inner")
    i = k.Input(shape=(8,))
    return k.Model(i, k.layers.Dense(2, name="out")(inner(i)))


def _shared_terminal(k):
    i = k.Input(shape=(4,))
    x = k.layers.Dense(3, name="head")(i)
    return k.Model(i, [x, x])


def _deep(k):
    layers = [k.Input(shape=(16,))] + [k.layers.Dense(16, name=f"d{i}") for i in range(200)]
    return k.Sequential(layers)


def _wide(k):
    i = k.Input(shape=(32,))
    x = k.layers.Dense(5000, name="wide")(i)
    return k.Model(i, k.layers.Dense(10, name="out")(x))


def _spacing(k, spacing_layer):
    return k.Sequential(
        [k.Input(shape=(8,)), k.layers.Dense(8, name="a"), spacing_layer(), k.layers.Dense(4, name="b")]
    )


CASES = {
    "tiny": _tiny,
    "cnn2d": _cnn2d,
    "rnn_unknown_time": _rnn_unknown_time,
    "lstm_states": _lstm_states,
    "conv3d": _conv3d,
    "embedding": _embedding,
    "unknown_spatial": _unknown_spatial,
    "multi_io": _multi_io,
    "dict_outputs": _dict_outputs,
    "shared_layer": _shared_layer,
    "nested": _nested,
    "shared_terminal": _shared_terminal,
    "deep_200": _deep,
    "wide_5000": _wide,
    "spacing": _spacing,
}

# View settings: name -> (view, keyword arguments).
VIEWS = {
    "graph": ("graph_view", {}),
    "graph_flat": ("graph_view", {"inout_as_tensor": False}),
    "graph_boxes": ("graph_view", {"show_neurons": False}),
    "layered": ("layered_view", {}),
    "layered_legend_dims": ("layered_view", {"legend": True, "show_dimension": True}),
    "layered_flat_x": ("layered_view", {"draw_volume": False, "one_dim_orientation": "x"}),
    "layered_text": ("layered_view", {"text_callable": "name_shape"}),
    "functional": ("functional_view", {}),
    "lenet": ("lenet_view", {}),
}


# Refusals that are the documented contract, not failures: drawing one node
# per neuron needs every non-batch dimension known.
_UNKNOWN_DIMENSION_CASES = ("rnn_unknown_time", "embedding", "unknown_spatial")
EXPECTED_ERRORS = {(case, "graph_flat"): "RuntimeError" for case in _UNKNOWN_DIMENSION_CASES}


def _keras():
    """Return the installed Keras module (standalone first, then tf.keras)."""
    try:
        import keras  # noqa: PLC0415

        return keras
    except ImportError:
        import tensorflow as tf  # noqa: PLC0415

        return tf.keras


def probe(root: Path, cases=None, package: str = "scikitplot.visualkeras") -> dict:
    """
    Render each case with each view and return the report.

    Parameters
    ----------
    root : Path
        Directory whose ``scikitplot`` package holds ``visualkeras``.
    cases : iterable of str, optional
        Case names to run; all of :data:`CASES` when None.
    package : str, optional
        The module that provides the views (``scikitplot.visualkeras``, or
        ``visualkeras`` for an upstream checkout on ``root``).

    Returns
    -------
    dict
        ``environment`` (versions) and ``results`` (one row per case and view).
    """
    sys.path.insert(0, str(root))
    k = _keras()
    import importlib  # noqa: PLC0415

    vk = importlib.import_module(package)

    env = {"python": sys.version.split()[0], "keras": getattr(k, "__version__", "?"), "package": package}
    try:
        env["backend"] = k.backend.backend()
    except Exception:  # noqa: BLE001 - informational only
        env["backend"] = "?"
    results = []
    for name in cases or CASES:
        build = CASES[name]
        for view_name, (view, kwargs) in VIEWS.items():
            row = {"case": name, "view": view_name}
            if not hasattr(vk, view):
                continue  # a view this package does not have
            try:
                model = build(k, vk.SpacingDummyLayer) if name == "spacing" else build(k)
            except Exception as exc:  # noqa: BLE001 - the report records it
                row.update(ok=False, stage="build", error=type(exc).__name__, message=str(exc)[:300])
                results.append(row)
                continue
            start = time.perf_counter()
            try:
                img = getattr(vk, view)(model, **kwargs)
                row.update(ok=True, size=list(getattr(img, "size", ()) or ()))
            except Exception as exc:  # noqa: BLE001 - the report records it
                if EXPECTED_ERRORS.get((name, view_name)) == type(exc).__name__:
                    row.update(ok=True, refused=type(exc).__name__, message=str(exc)[:300])
                    row["seconds"] = round(time.perf_counter() - start, 3)
                    results.append(row)
                    continue
                tb = traceback.extract_tb(exc.__traceback__)
                where = next((f"{Path(f.filename).name}:{f.lineno}" for f in reversed(tb) if "visualkeras" in f.filename and "probe_models" not in f.filename), "")
                row.update(ok=False, stage="render", error=type(exc).__name__, message=str(exc)[:300], where=where)
            row["seconds"] = round(time.perf_counter() - start, 3)
            results.append(row)
    return {"environment": env, "results": results}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, help="directory holding the package (scikitplot/visualkeras, or visualkeras)")
    ap.add_argument("--package", default="scikitplot.visualkeras", help="module providing the views (default: %(default)s)")
    ap.add_argument("--case", action="append", choices=sorted(CASES), help="run only this case (repeatable)")
    ap.add_argument("--json", type=Path, help="write the report here")
    ap.add_argument("--list", action="store_true", help="list cases and views, then exit")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.list:
        logger.info("cases: %s", ", ".join(CASES))
        logger.info("views: %s", ", ".join(VIEWS))
        return 0
    if a.root is None or not (a.root / Path(*a.package.split("."))).is_dir():
        ap.error(f"--root must hold the {a.package} package")
    try:
        report = probe(a.root.resolve(), a.case, a.package)
    except ImportError as exc:
        logger.error("neither Keras nor TensorFlow imports: %s", exc)
        return 2
    failed = [r for r in report["results"] if not r["ok"]]
    for r in report["results"]:
        status = "ok  " if r["ok"] else "FAIL"
        extra = (f" refused as expected ({r['refused']})" if r.get("refused") else f" {r.get('size')}") if r["ok"] else f" {r['error']} at {r.get('where', r.get('stage'))}: {r['message'][:120]}"
        logger.info("%s %-18s %-20s %6.2fs%s", status, r["case"], r["view"], r.get("seconds", 0.0), extra)
    logger.info("%s: %d of %d failed", report["environment"], len(failed), len(report["results"]))
    if a.json:
        a.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
