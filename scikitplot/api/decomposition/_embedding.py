# scikitplot/api/decomposition/_embedding.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""A picture of a table of vectors, such as the embeddings of a corpus."""

from __future__ import annotations

from typing import Any, NamedTuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..._docstrings import _docstring
from ...utils._matplotlib import save_plot_decorator
from ..metrics._retrieval import _shared

__all__ = [
    "plot_embedding_projection",
    "project_embeddings",
]

#: How the plot writes a method, and its axes.
_METHODS = {
    "pca": ("PCA", "PC"),
    "tsne": ("t-SNE", "t-SNE "),
    "umap": ("UMAP", "UMAP "),
}

#: What :func:`project_embeddings` sets itself.
_OWN_OPTIONS = {"metric", "n_components", "random_state"}

#: So many groups get a colour. With more, the last one is "other".
_MOST_GROUPS = 10

#: One shape for each group, so that the colour is not the only sign.
_MARKERS = "os^DvPX*<>"

#: The colours of "tab10": the first four stay apart for colour-blind readers
#: too, and gray is the last, because "other" is gray.
_COLOR_ORDER = [0, 8, 3, 9, 5, 2, 6, 4, 1, 7]

#: How a row without a label looks.
_NO_LABEL = {"label": "no label", "color": "0.3", "marker": "x"}

#: A longer name of a group is cut in the middle.
_LONGEST_NAME = 40

#: So many points of a small group are in every sample.
_FEW = 5

#: How many numbers are checked at once (32 MB).
_CHECKED_AT_ONCE = 4_000_000

#: The trust score compares every point with every other: 8 GB for this many.
_MOST_FOR_TRUST = 20_000

_docstring.interpd.register(
    _embedding_projection_doc="""\
labels : array-like of shape (n_rows,), optional, default=None
    What the colour shows, one for each row of `X`. Text, and whole numbers
    with at most 10 different values, are groups. Other numbers get a colour
    bar. Numbers that name a group, such as those of a clustering, can be
    given as text: ``labels.astype(str)``.

method : {'pca', 'tsne', 'umap'}, optional, default='pca'
    How the vectors get two dimensions. ``'umap'`` needs the package
    ``umap-learn``.

metric : {'cosine', 'euclidean'}, optional, default='cosine'
    What makes two vectors similar: the same direction, or a small distance.
    With ``'euclidean'`` the length of the vectors counts too.

max_points : int or None, optional, default=5000
    With more rows a sample is drawn, the same one for the same `seed`. Each
    label keeps its share, and a small group at least 5 points. If None, all
    rows are used.

seed : int, optional, default=0
    Seed of the sample and of the method.

method_options : dict, optional, default=None
    More options for :class:`~sklearn.decomposition.PCA`,
    :class:`~sklearn.manifold.TSNE` or ``umap.UMAP``, such as
    ``{"perplexity": 10}``.

trustworthiness : bool, optional, default=False
    Whether to calculate :func:`sklearn.manifold.trustworthiness`: from 0 to
    1, how many neighbours in the picture are neighbours in truth.\
""",
)


class EmbeddingProjection(NamedTuple):
    """
    The points of a projection, as :func:`project_embeddings` returns them.

    Attributes
    ----------
    points : numpy.ndarray of shape (n_points, 2)
        The place of each point.
    rows : numpy.ndarray of shape (n_points,)
        The row of the table that each point stands for, in increasing order.
    n_rows : int
        How many rows the table has.
    method, metric : str
        How the points were calculated.
    variance : tuple of float or None
        The share of the variance on each axis. Only PCA has one.
    trustworthiness : float or None
        The score, when it was asked for.
    """

    points: np.ndarray
    rows: np.ndarray
    n_rows: int
    method: str
    metric: str
    variance: tuple[float, float] | None
    trustworthiness: float | None


class _Labels(NamedTuple):
    """
    Labels that can be drawn: the `codes` of groups, or `numbers`.

    A code is the place in `names`. The last name is that of the small groups
    together when `has_other`, and one more code is that of rows without label.
    """

    title: str | None
    names: list[str]
    has_other: bool
    codes: np.ndarray | None
    numbers: np.ndarray | None


def _name_rows(wrong: np.ndarray) -> str:
    """Return the first rows where *wrong* is true, as text."""
    rows = np.flatnonzero(wrong)
    more = f" and {len(rows) - 5} more" if len(rows) > 5 else ""
    return f"row {', '.join(map(str, rows[:5]))}{more}"


def _check_vectors(X: Any, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the table, not copied, and the largest absolute value of each row.

    Raises
    ------
    TypeError
        If it does not hold real numbers, or is sparse.
    ValueError
        If it is no table, is too small, or a row cannot be drawn. The message
        names the row.
    """
    if hasattr(X, "tocsr"):
        raise TypeError(
            "X is a sparse matrix. Give it fewer columns first, for example with "
            "sklearn.decomposition.TruncatedSVD"
        )
    table = np.asarray(X)
    if table.ndim != 2:
        raise ValueError(f"X must have a row for each vector, got shape {table.shape}")
    if table.dtype.kind not in "iuf":
        raise TypeError(f"X must hold real numbers, got {table.dtype}")
    if table.shape[0] < 3 or table.shape[1] < 2:
        raise ValueError(
            f"X needs at least 3 rows and 2 columns, got shape {table.shape}"
        )
    step = max(1, _CHECKED_AT_ONCE // table.shape[1])
    peaks = np.concatenate(
        [
            np.abs(table[start : start + step].astype(float)).max(axis=1)
            for start in range(0, len(table), step)
        ]
    )
    if not np.isfinite(peaks).all():
        raise ValueError(f"X has NaN or infinity in {_name_rows(~np.isfinite(peaks))}")
    if metric == "cosine" and not peaks.all():
        raise ValueError(
            f"X has only zeros in {_name_rows(peaks == 0)}, and zeros have no "
            "direction. Leave them out, or use metric='euclidean'"
        )
    return table, peaks


def _short_text(name: Any) -> str:
    """Return *name* for the legend. The end stays, because paths differ there."""
    text = str(name)
    half = _LONGEST_NAME // 2
    if len(text) > _LONGEST_NAME:
        text = f"{text[:half]}\N{HORIZONTAL ELLIPSIS}{text[-half:]}"
    return _shared.text_of(text)


def _read_labels(labels: Any, n_rows: int) -> _Labels | None:
    """
    Return the groups or the numbers that the colour shows.

    Raises
    ------
    ValueError
        If there is not one label for each row, or one is infinite.
    """
    if labels is None:
        return None
    series = pd.Series(labels)
    if len(series) != n_rows:
        raise ValueError(f"labels has {len(series)} entries, but X has {n_rows} rows")
    title = None if series.name is None else _short_text(series.name)
    missing = series.isna().to_numpy()
    kind = pd.api.types
    if (
        kind.is_numeric_dtype(series)
        and not kind.is_bool_dtype(series)
        and not missing.all()
        and not (kind.is_integer_dtype(series) and series.nunique() <= _MOST_GROUPS)
    ):
        numbers = series.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(numbers).any():
            raise ValueError(f"labels has infinity in {_name_rows(np.isinf(numbers))}")
        return _Labels(title, [], False, None, numbers)

    found, places, sizes = np.unique(
        series[~missing].astype(str).to_numpy(dtype=str),
        return_inverse=True,
        return_counts=True,
    )
    order = np.argsort(-sizes, kind="stable")  # the largest first, then by name
    names = [_short_text(name) for name in found[order]]
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(len(order))
    has_other = len(names) > _MOST_GROUPS
    if has_other:
        last = _MOST_GROUPS - 1
        ranks = np.minimum(ranks, last)
        names[last:] = [f"other: {len(names) - last} labels"]
    codes = np.full(n_rows, len(names))
    codes[~missing] = ranks[places]
    return _Labels(title, names, has_other, codes, None)


def _draw_rows(
    codes: np.ndarray | None, n_rows: int, max_points: int | None, seed: int
) -> np.ndarray:
    """
    Return the rows to show, in increasing order.

    Notes
    -----
    **Developer notes.** Every group gets its few points first. The others are
    shared out by size, and what the rounding leaves goes to the largest rests.
    """
    if max_points is None or n_rows <= max_points:
        return np.arange(n_rows)
    codes = np.zeros(n_rows, dtype=int) if codes is None else codes
    sizes = np.bincount(codes)
    take = np.minimum(sizes, min(_FEW, max_points // len(sizes)))
    share = (max_points - take.sum()) * (sizes - take) / (n_rows - take.sum())
    take = take + np.floor(share).astype(int)
    take[np.argsort(-(share % 1), kind="stable")[: max_points - take.sum()]] += 1
    generator = np.random.default_rng(seed)
    return np.sort(
        np.concatenate(
            [
                generator.choice(np.flatnonzero(codes == code), count, replace=False)
                for code, count in enumerate(take)
            ]
        )
    )


def _umap_class() -> Any:
    """Return ``umap.UMAP``, or say what to install."""
    try:
        from umap import UMAP  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "method='umap' needs the package umap-learn, which cannot be imported "
            f"here ({exc}). Install it with: python -m pip install umap-learn. "
            "method='tsne' and method='pca' work without it"
        ) from exc
    return UMAP


def _calculate(
    table: np.ndarray, method: str, metric: str, seed: int, options: dict[str, Any]
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Return the points, and for PCA the share of the variance on each axis."""
    from sklearn.decomposition import PCA  # noqa: PLC0415
    from sklearn.manifold import TSNE  # noqa: PLC0415

    if method == "pca":
        model = PCA(n_components=2, random_state=seed, **options)
        points = model.fit_transform(table)
        return points, tuple(map(float, model.explained_variance_ratio_))

    name, usual = {"tsne": ("perplexity", 30), "umap": ("n_neighbors", 15)}[method]
    size = options.get(name, usual)
    if size >= len(table):
        raise ValueError(
            f"{name}={size} needs more than {size} points, got {len(table)}. Use "
            f"method='pca', or a smaller one: method_options={{{name!r}: ...}}"
        )
    if method == "umap":
        # One job: with more of them the same seed gives other points.
        options = {"n_jobs": 1, **options}
        model = _umap_class()(
            n_components=2, metric=metric, random_state=seed, **options
        )
        return np.asarray(model.fit_transform(table)), None
    if table.shape[1] > 50:
        # As scikit-learn advises: much faster, and it takes noise away.
        table = PCA(min(50, len(table)), random_state=seed).fit_transform(table)
    model = TSNE(n_components=2, random_state=seed, **options)
    return model.fit_transform(table), None


@_docstring.interpd
def project_embeddings(
    X: Any,
    labels: Any = None,
    *,
    method: str = "pca",
    metric: str = "cosine",
    max_points: int | None = 5000,
    seed: int = 0,
    method_options: dict[str, Any] | None = None,
    trustworthiness: bool = False,
) -> EmbeddingProjection:
    """
    Calculate the points that :func:`plot_embedding_projection` draws.

    Give the result to the plot in place of `X`, as often as you want: with
    other labels, or on other axes. Nothing is calculated twice then.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    X : array-like of shape (n_rows, n_columns)
        The vectors, one in each row.

    %(_embedding_projection_doc)s

    Returns
    -------
    EmbeddingProjection
        A named tuple: ``points``, the ``rows`` of `X` that they stand for,
        ``n_rows``, ``method``, ``metric``, ``variance`` and
        ``trustworthiness``.

    Raises
    ------
    TypeError, ValueError
        If an input is wrong. The message names the row.
    ImportError
        If ``method='umap'`` and ``umap-learn`` is not installed.

    See Also
    --------
    plot_embedding_projection : Draw the points.

    Notes
    -----
    **Developer notes.** Every row is checked, also those that are not in the
    sample: else an error would come and go with the seed. All else is
    calculated on the sample alone. For ``metric='cosine'`` each vector gets
    length 1. The squared distance of two of them is twice their cosine
    distance, so methods that know only the plain distance fit too.

    Examples
    --------
    >>> import numpy as np
    >>> from scikitplot.api.decomposition import project_embeddings
    >>> X = np.random.default_rng(0).normal(size=(200, 16))
    >>> projection = project_embeddings(X, max_points=50)
    >>> projection.points.shape, projection.n_rows
    ((50, 2), 200)
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {tuple(_METHODS)}, got {method!r}")
    if metric not in ("cosine", "euclidean"):
        raise ValueError(f"metric must be 'cosine' or 'euclidean', got {metric!r}")
    if max_points is not None:
        _shared.check_count(max_points, "max_points", least=3)
    _shared.check_count(seed, "seed", least=0)
    options = dict(method_options or {})
    if _OWN_OPTIONS & set(options):
        raise ValueError(
            f"method_options cannot set {', '.join(sorted(_OWN_OPTIONS & set(options)))}"
        )
    if method == "umap":
        _umap_class()
    table, peaks = _check_vectors(X, metric)
    known = _read_labels(labels, len(table))
    codes = None if known is None else known.codes
    rows = _draw_rows(codes, len(table), max_points, seed)
    if trustworthiness and not 10 < len(rows) <= _MOST_FOR_TRUST:
        raise ValueError(
            f"trustworthiness needs 11 to {_MOST_FOR_TRUST} points, got {len(rows)}"
        )

    vectors = table[rows].astype(float)
    if metric == "cosine":
        vectors /= peaks[rows, None]  # else the square of a small number is 0
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.ptp(vectors, axis=0).max() <= 1e-12 * np.abs(vectors).max():
        same = "point in the same direction" if metric == "cosine" else "are equal"
        raise ValueError(f"all {len(rows)} rows {same}, so there is nothing to see")

    points, variance = _calculate(vectors, method, metric, seed, options)
    score = None
    if trustworthiness:
        from sklearn import manifold  # noqa: PLC0415

        score = float(manifold.trustworthiness(vectors, points, n_neighbors=5))
    return EmbeddingProjection(
        points, rows, len(table), method, metric, variance, score
    )


def _group_styles(known: _Labels, cmap: Any) -> list[dict[str, Any]]:
    """Return name, colour and shape of each group, and of rows without label."""
    if cmap is None:
        colors = [plt.get_cmap("tab10")(place) for place in _COLOR_ORDER]
    else:
        colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(known.names)))
    styles = [
        {"label": name, "color": color, "marker": marker}
        for name, color, marker in zip(known.names, colors, _MARKERS)
    ]
    if known.has_other:
        styles[-1].update(color="0.6", marker=".")
    return [*styles, _NO_LABEL]


def _adjustable(ax: mpl.axes.Axes) -> str:
    """Return what gives way for one scale: the limits, or the box of shared axes."""
    shared = [ax.get_shared_x_axes(), ax.get_shared_y_axes()]
    return "box" if all(len(g.get_siblings(ax)) > 1 for g in shared) else "datalim"


def _draw_groups(
    ax: Any,
    projection: EmbeddingProjection,
    known: _Labels,
    cmap: Any,
    style: dict[str, Any],
) -> list[Any]:
    """Draw each group, and return what the legend shows."""
    shown = known.codes[projection.rows]
    in_table = np.bincount(known.codes)
    handles = []
    for code, look in enumerate(_group_styles(known, cmap)[: len(in_table)]):
        here = projection.points[shown == code]
        # The small groups come last, so that they lie on top.
        behind = look["marker"] in ".x"
        ax.scatter(*here.T, zorder=1 if behind else 2, **{**style, **look})
        count = f"{in_table[code]:,}"
        if len(shown) < len(known.codes):
            count = f"{len(here):,} of {count}"
        handles.append(
            mpl.lines.Line2D(
                [], [], linestyle="", **{**look, "label": f"{look['label']} ({count})"}
            )
        )
    return handles


def _draw_numbers(
    ax: mpl.axes.Axes,
    projection: EmbeddingProjection,
    known: _Labels,
    cmap: Any,
    style: dict[str, Any],
    legend_style: dict[str, Any] | None,
) -> None:
    """Draw points in the colour of their number, and the bar if it has a style."""
    numbers = known.numbers[projection.rows]
    empty = np.isnan(numbers)
    if empty.any():
        ax.scatter(*projection.points[empty].T, **{**style, **_NO_LABEL})
        if legend_style:
            ax.legend(**legend_style)
    drawn = ax.scatter(
        *projection.points[~empty].T,
        c=numbers[~empty],
        cmap=cmap or "viridis",
        **style,
    )
    if legend_style:
        # From the colours alone: the points are transparent, the bar is not.
        colors = mpl.cm.ScalarMappable(norm=drawn.norm, cmap=drawn.cmap)
        colors.set_array([])
        bar = ax.figure.colorbar(colors, ax=ax)
        bar.set_label(known.title or "", fontsize=legend_style["fontsize"])


def _finished(projection: EmbeddingProjection, settings: dict[str, Any]) -> None:
    """Refuse settings that come too late for points that are there already."""
    usual = project_embeddings.__kwdefaults__
    late = [
        name
        for name, value in settings.items()
        if value not in (usual[name], getattr(projection, name, usual[name]))
    ]
    if late:
        raise ValueError(
            f"X is calculated already, so {', '.join(late)} would change nothing. "
            "Give it to project_embeddings"
        )


@save_plot_decorator
@_docstring.interpd
def plot_embedding_projection(
    X: Any,
    labels: Any = None,
    *,
    method: str = "pca",
    metric: str = "cosine",
    max_points: int | None = 5000,
    seed: int = 0,
    method_options: dict[str, Any] | None = None,
    trustworthiness: bool = False,
    ## plotting params
    title: str = "Embedding Projection",
    title_fontsize: Any = "large",
    text_fontsize: Any = "medium",
    cmap: Any = None,
    alpha: float = 0.5,
    show_labels: bool = True,
    ## additional params
    **kwargs: Any,
) -> mpl.axes.Axes:
    """
    Plot vectors, such as the embeddings of a corpus, as points on a plane.

    The plot shows which subjects a corpus has, what stands apart, and where
    the gaps are. It needs no model and no labels.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    X : array-like of shape (n_rows, n_columns) or EmbeddingProjection
        The vectors, one in each row, or what :func:`project_embeddings`
        returned for them.

    %(_embedding_projection_doc)s

    title : str, optional, default='Embedding Projection'
        Title of the generated plot. The line below it always names the method,
        the metric and how many rows are shown.

    title_fontsize : str or int, optional, default='large'
        Font size for the plot title.

    text_fontsize : str or int, optional, default='medium'
        Font size for the text in the plot.

    cmap : None, str or matplotlib.colors.Colormap, optional, default=None
        Colormap used for plotting. If None, ``'tab10'`` for groups and
        ``'viridis'`` for numbers.

    alpha : float, optional, default=0.5
        How opaque a point is. Points on top of each other look darker.

    show_labels : bool, optional, default=True
        Whether to display the legend or the colour bar.

    **kwargs : dict
        Generic keyword arguments.

    Other Parameters
    ----------------
    %(_validate_plotting_kwargs_doc)s

    %(_save_plot_decorator_kwargs_doc)s

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.

    Raises
    ------
    TypeError, ValueError
        If an input is wrong. The message names the row. No figure is made then.
    ImportError
        If ``method='umap'`` and ``umap-learn`` is not installed.

    See Also
    --------
    project_embeddings : The same points as numbers, to draw them again.
    plot_pca_2d_projection : The projection of a fitted estimator.

    Notes
    -----
    **User notes.** With ``'tsne'`` and ``'umap'`` only the neighbours of a
    point mean something: the distance between two groups and the size of a
    group do not. So their axes have no numbers. With ``'pca'`` distances mean
    something, but look at the axes: when both show only a few percent of the
    variance, the picture shows next to nothing of the vectors.

    A group far away from all others is often a fault of the corpus, such as
    pieces that are nearly empty. A dark point can be the same text many times.

    **Developer notes.** The calculation is in :func:`project_embeddings`.

    Examples
    --------
    .. plot::
      :include-source:
      :align: center
      :context: close-figs
      :alt: Three groups of vectors on a plane

      >>> import numpy as np
      >>> import scikitplot as skplt
      >>> rng = np.random.default_rng(0)
      >>> subjects = np.repeat(["law", "sport", "music"], [300, 200, 100])
      >>> middle = {name: rng.normal(size=64) for name in ["law", "sport", "music"]}
      >>> X = np.array([middle[name] + rng.normal(size=64) for name in subjects])
      >>> ax = skplt.decomposition.plot_embedding_projection(X, subjects)

    """
    _shared.check_options(kwargs)
    settings = {
        "method": method,
        "metric": metric,
        "max_points": max_points,
        "seed": seed,
        "method_options": method_options,
        "trustworthiness": trustworthiness,
    }
    if labels is not None:
        labels = pd.Series(labels)  # what can be read only once is read here
    if isinstance(X, EmbeddingProjection):
        _finished(X, settings)
        projection = X
    else:
        projection = project_embeddings(X, labels, **settings)
    known = _read_labels(labels, projection.n_rows)

    ax = _shared.make_axes(kwargs)
    count = len(projection.rows)
    # Small enough for many points, large enough to see the shapes.
    style = {"alpha": alpha, "s": float(np.clip(60_000 / count, 6, 36))}
    legend_style = {"fontsize": text_fontsize, "loc": "upper left"}
    if known is None:
        ax.scatter(*projection.points.T, color="C0", **style)
    elif known.numbers is None:
        handles = _draw_groups(ax, projection, known, cmap, style)
        if show_labels:
            ax.legend(
                handles=handles,
                title=known.title,
                bbox_to_anchor=(1.01, 1),
                **legend_style,
            )
    else:
        _draw_numbers(
            ax, projection, known, cmap, style, legend_style if show_labels else None
        )

    name, axis = _METHODS[projection.method]
    facts = [name, projection.metric]
    if count < projection.n_rows:
        facts.append(f"{count:,} of {projection.n_rows:,} rows shown")
    else:
        facts.append(f"{count:,} rows")
    if projection.trustworthiness is not None:
        facts.append(f"trustworthiness {projection.trustworthiness:.2f}")
    ax.set_title(title, fontsize=title_fontsize, pad=20)
    ax.annotate(
        ", ".join(facts),
        xy=(0.5, 1),
        xytext=(0, 5),
        xycoords="axes fraction",
        textcoords="offset points",
        ha="center",
        fontsize="small",
    )
    ax.tick_params(labelsize=text_fontsize)
    if projection.variance is None:
        ax.set(xticks=[], yticks=[])
        shares = ["", ""]
    else:
        shares = [
            f" ({100 * share:.2g} % of the variance)" for share in projection.variance
        ]
    ax.set_xlabel(f"{axis}1{shares[0]}", fontsize=text_fontsize)
    ax.set_ylabel(f"{axis}2{shares[1]}", fontsize=text_fontsize)
    # Both axes have one scale: else a distance depends on its direction.
    ax.set_aspect("equal", adjustable=_adjustable(ax))
    return ax
