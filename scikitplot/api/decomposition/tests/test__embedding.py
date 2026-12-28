# scikitplot/api/decomposition/tests/test__embedding.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""The picture of a table of vectors."""

import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from .. import plot_embedding_projection, project_embeddings
from .._embedding import EmbeddingProjection


@pytest.fixture(autouse=True)
def no_figure_stays_open():
    yield
    plt.close("all")


def two_groups(each=50, columns=384):
    """
    Return two groups of vectors of very different length, and their names.

    Each group has a direction of its own, as the texts of a subject have.
    """
    generator = np.random.default_rng(0)
    middles = generator.normal(0, 0.8, (2, columns))
    vectors = np.repeat(middles, each, axis=0)
    vectors += generator.normal(0, 1, vectors.shape)
    vectors *= generator.uniform(1, 20, (2 * each, 1))
    return vectors, np.repeat(["one", "two"], each)


def noise(rows=100, columns=8, seed=0):
    return np.random.default_rng(seed).normal(size=(rows, columns))


def in_the_wrong_group(points):
    """Count the points that are nearer to the middle of the other group."""
    half = len(points) // 2
    to_one, to_two = (
        np.linalg.norm(points - part.mean(axis=0), axis=1)
        for part in (points[:half], points[half:])
    )
    return int(
        (to_one[:half] > to_two[:half]).sum() + (to_two[half:] > to_one[half:]).sum()
    )


def legend_of(ax):
    return [text.get_text() for text in ax.get_legend().get_texts()]


def facts_of(ax):
    """Return the line below the title."""
    (line,) = [text.get_text() for text in ax.texts]
    return line


# ---------------------------------------------------------------- the points


@pytest.mark.parametrize("method", ["pca", "tsne", "umap"])
def test_with_cosine_no_point_is_in_the_wrong_group(method):
    if method == "umap":
        pytest.importorskip("umap")
    vectors, _ = two_groups()
    projection = project_embeddings(vectors, method=method)
    assert projection.points.shape == (100, 2)
    assert in_the_wrong_group(projection.points) == 0


def test_a_group_without_a_direction_stands_apart_with_pca():
    # Its vectors are as far from each other as from the other group, so only a
    # method that looks at all of them together can show it.
    generator = np.random.default_rng(0)
    vectors = np.r_[
        generator.normal(0, 1, (50, 384)), generator.normal(0.8, 1, (50, 384))
    ]
    vectors *= generator.uniform(1, 20, (100, 1))
    assert in_the_wrong_group(project_embeddings(vectors).points) == 0
    plain = project_embeddings(vectors, metric="euclidean").points
    assert in_the_wrong_group(plain) == 12


def test_the_length_of_a_vector_counts_only_with_euclidean():
    vectors, _ = two_groups()
    longer = vectors * np.linspace(1, 9, len(vectors))[:, None]
    same = [project_embeddings(x).points for x in (vectors, longer)]
    np.testing.assert_allclose(*same, atol=1e-9)
    other = [
        project_embeddings(x, metric="euclidean").points for x in (vectors, longer)
    ]
    assert not np.allclose(*other)


def test_pca_is_that_of_scikit_learn():
    from sklearn.decomposition import PCA

    x = noise() * np.arange(1, 9)
    model = PCA(2, svd_solver="full")
    expected = model.fit_transform(x)
    projection = project_embeddings(x, metric="euclidean")
    np.testing.assert_allclose(np.abs(projection.points), np.abs(expected), atol=1e-8)
    np.testing.assert_allclose(projection.variance, model.explained_variance_ratio_)


def test_cosine_is_the_same_for_vectors_of_length_one():
    x = noise() * np.arange(1, 9)
    projection = project_embeddings(x)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    plain = project_embeddings(unit, metric="euclidean")
    np.testing.assert_allclose(projection.points, plain.points, atol=1e-9)
    np.testing.assert_allclose(projection.variance, plain.variance)


@pytest.mark.parametrize("method", ["pca", "tsne"])
def test_the_same_call_gives_the_same_points(method):
    x = noise(300, 60)
    first, second = (
        project_embeddings(x, method=method, max_points=100) for _ in range(2)
    )
    assert np.array_equal(first.points, second.points)
    assert np.array_equal(first.rows, second.rows)
    other = project_embeddings(x, method=method, max_points=100, seed=1)
    assert not np.array_equal(first.rows, other.rows)


def test_tsne_of_many_columns_goes_through_fifty(monkeypatch):
    from sklearn import manifold

    seen = []

    class Watched(manifold.TSNE):
        def fit_transform(self, X, y=None):
            seen.append(X.shape)
            return super().fit_transform(X)

    monkeypatch.setattr(manifold, "TSNE", Watched)
    project_embeddings(noise(60, 200), method="tsne")
    project_embeddings(noise(60, 20), method="tsne")
    project_embeddings(noise(40, 200), method="tsne")
    assert seen == [(60, 50), (60, 20), (40, 40)]


def test_small_and_large_numbers_and_other_kinds_of_tables():
    x = noise()
    expected = project_embeddings(x).points
    for other in (x * 1e-200, x * 1e200, x.tolist(), pd.DataFrame(x)):
        np.testing.assert_allclose(
            project_embeddings(other).points, expected, atol=1e-9
        )
    whole = np.random.default_rng(0).integers(-128, 128, (50, 8)).astype(np.int8)
    np.testing.assert_allclose(
        project_embeddings(whole).points,
        project_embeddings(whole.astype(float)).points,
    )


def test_the_table_of_the_caller_stays_as_it_is():
    x = noise()
    before = x.copy()
    project_embeddings(x)
    project_embeddings(x, max_points=20)
    assert np.array_equal(x, before)


def test_trustworthiness_is_that_of_scikit_learn():
    from sklearn.manifold import trustworthiness

    x = noise()
    projection = project_embeddings(x, metric="euclidean", trustworthiness=True)
    assert projection.trustworthiness == pytest.approx(
        trustworthiness(x, projection.points, n_neighbors=5)
    )
    assert project_embeddings(x).trustworthiness is None


# ---------------------------------------------------------------- the sample


def test_each_label_keeps_its_share_and_a_small_one_a_few_points():
    labels = np.repeat(["large", "middle", "small", "tiny"], [7000, 2960, 37, 3])
    labels = np.random.default_rng(0).permutation(labels)
    projection = project_embeddings(noise(10_000), labels, max_points=1000)
    drawn = pd.Series(labels[projection.rows]).value_counts()
    assert len(projection.rows) == len(set(projection.rows)) == 1000
    assert (np.diff(projection.rows) > 0).all()
    assert drawn["large"] == pytest.approx(700, abs=8)
    assert drawn["middle"] == pytest.approx(296, abs=8)
    assert drawn["small"] >= 5
    assert drawn["tiny"] == 3


@pytest.mark.parametrize("max_points", [3, 7, 99, 100, 101, None])
def test_the_sample_has_the_size_that_was_asked_for(max_points):
    labels = [f"label {number % 30}" for number in range(100)]
    projection = project_embeddings(noise(), labels, max_points=max_points)
    assert len(projection.rows) == min(100, max_points or 100)
    assert projection.n_rows == 100


def test_the_points_are_those_of_their_rows():
    x = noise(500)
    projection = project_embeddings(x, max_points=50)
    alone = project_embeddings(x[projection.rows])
    np.testing.assert_allclose(projection.points, alone.points)


# ---------------------------------------------------------------- the picture


def test_the_plot_says_what_it_shows():
    vectors, names = two_groups()
    ax = plot_embedding_projection(vectors, names, max_points=40)
    assert ax.get_title() == "Embedding Projection"
    assert facts_of(ax) == "PCA, cosine, 40 of 100 rows shown"
    assert legend_of(ax) == ["one (20 of 50)", "two (20 of 50)"]
    variance = project_embeddings(vectors, names, max_points=40).variance
    assert ax.get_xlabel() == f"PC1 ({100 * variance[0]:.2g} % of the variance)"
    assert ax.get_ylabel() == f"PC2 ({100 * variance[1]:.2g} % of the variance)"
    assert ax.get_aspect() in (1, "equal")
    drawn = np.concatenate([c.get_offsets() for c in ax.collections])
    assert drawn.shape == (40, 2)


def test_without_a_sample_and_with_the_score():
    ax = plot_embedding_projection(noise(), metric="euclidean", trustworthiness=True)
    score = project_embeddings(
        noise(), metric="euclidean", trustworthiness=True
    ).trustworthiness
    assert facts_of(ax) == f"PCA, euclidean, 100 rows, trustworthiness {score:.2f}"
    assert ax.get_legend() is None
    assert len(ax.collections) == 1


def test_tsne_has_no_numbers_on_its_axes():
    ax = plot_embedding_projection(noise(), method="tsne")
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("t-SNE 1", "t-SNE 2")
    assert len(ax.get_xticks()) == len(ax.get_yticks()) == 0
    assert facts_of(ax).startswith("t-SNE, cosine")
    assert len(plot_embedding_projection(noise()).get_xticks()) > 0


def test_ten_labels_have_a_colour_and_a_shape_each():
    labels = pd.Series([f"label {number % 10}" for number in range(100)], name="topic")
    ax = plot_embedding_projection(noise(), labels)
    colors = {tuple(drawn.get_facecolor()[0]) for drawn in ax.collections}
    shapes = {drawn.get_paths()[0].vertices.tobytes() for drawn in ax.collections}
    assert len(ax.collections) == len(colors) == len(shapes) == 10
    assert len(legend_of(ax)) == 10
    assert ax.get_legend().get_title().get_text() == "topic"


def test_with_more_labels_the_largest_nine_and_other():
    sizes = [30, 28, 26, 24, 22, 20, 18, 16, 14, 3, 2, 1]
    labels = np.repeat([f"label {number:02}" for number in range(12)], sizes)
    ax = plot_embedding_projection(noise(len(labels)), labels)
    expected = [f"label {n:02} ({size})" for n, size in enumerate(sizes[:9])]
    assert legend_of(ax) == [*expected, "other: 3 labels (6)"]
    assert [len(c.get_offsets()) for c in ax.collections] == [*sizes[:9], 6]


def test_names_are_drawn_as_they_are():
    names = pd.Series([r"$\wrong$", "_hidden"] * 50, name="$x_")
    ax = plot_embedding_projection(noise(), names)
    ax.figure.canvas.draw()
    assert legend_of(ax) == [r"\$\wrong\$ (50)", " _hidden (50)"]
    assert ax.get_legend().get_title().get_text() == r"\$x_"


def test_a_long_name_keeps_its_end():
    names = [f"/data/{'folder/' * 20}{end}" for end in ("one.md", "two.md")] * 50
    ax = plot_embedding_projection(noise(), names)
    one, two = legend_of(ax)
    assert one.startswith("/data/folder/")
    assert one.endswith("folder/one.md (50)")
    assert two.endswith("folder/two.md (50)")
    assert len(one) < 50


def test_a_label_keeps_its_points():
    vectors, names = two_groups()
    mixed = np.random.default_rng(1).permutation(len(names))
    ax = plot_embedding_projection(vectors[mixed], names[mixed])
    points = project_embeddings(vectors[mixed]).points
    for name, drawn in zip(["one", "two"], ax.collections):
        np.testing.assert_allclose(drawn.get_offsets(), points[names[mixed] == name])


@pytest.mark.parametrize("nothing", [None, np.nan, pd.NA])
def test_a_row_without_a_label_is_shown_as_that(nothing):
    labels = ["a"] * 60 + ["b"] * 30 + [nothing] * 10
    ax = plot_embedding_projection(noise(), labels)
    assert legend_of(ax) == ["a (60)", "b (30)", "no label (10)"]
    ax = plot_embedding_projection(noise(), [nothing] * 100)
    assert legend_of(ax) == ["no label (100)"]


def test_numbers_get_a_colour_bar():
    x, numbers = noise(), pd.Series(np.linspace(0, 5, 100), name="length")
    ax = plot_embedding_projection(x, numbers)
    (drawn,) = ax.collections
    np.testing.assert_allclose(drawn.get_array(), numbers)
    assert ax.get_legend() is None
    assert ax.figure.axes[1].get_ylabel() == "length"
    numbers[:10] = np.nan
    ax = plot_embedding_projection(x, numbers)
    assert legend_of(ax) == ["no label"]
    assert [len(c.get_offsets()) for c in ax.collections] == [10, 90]


def test_whole_numbers_are_groups_up_to_ten():
    groups = np.arange(100) % 10
    assert len(legend_of(plot_embedding_projection(noise(), groups))) == 10
    assert len(legend_of(plot_embedding_projection(noise(), groups > 4))) == 2
    more = np.arange(100) % 11
    assert plot_embedding_projection(noise(), more).get_legend() is None
    assert len(legend_of(plot_embedding_projection(noise(), more.astype(str)))) == 10


def test_show_labels_false_takes_the_legend_and_the_bar_away():
    ax = plot_embedding_projection(noise(), ["a", "b"] * 50, show_labels=False)
    assert ax.get_legend() is None
    ax = plot_embedding_projection(noise(), np.linspace(0, 1, 100), show_labels=False)
    assert len(ax.figure.axes) == 1


def test_another_colour_map():
    from matplotlib.colors import to_hex

    ax = plot_embedding_projection(noise(), ["a", "b"] * 50, cmap="viridis")
    colors = [to_hex(line.get_color()) for line in ax.get_legend().get_lines()]
    assert colors == [to_hex(plt.get_cmap("viridis")(end)) for end in (0.0, 1.0)]


def test_points_are_transparent():
    for labels in (None, ["a", "b"] * 50, np.linspace(0, 1, 100)):
        ax = plot_embedding_projection(noise(), labels, alpha=0.3)
        assert {c.get_alpha() for c in ax.collections} == {0.3}


def test_points_that_are_there_are_not_calculated_again(monkeypatch):
    from .. import _embedding

    x, labels = noise(), ["a", "b"] * 50
    projection = project_embeddings(x, labels, method="tsne", max_points=60)
    monkeypatch.setattr(_embedding, "_calculate", None)
    ax = plot_embedding_projection(projection, labels, method="tsne")
    assert facts_of(ax) == "t-SNE, cosine, 60 of 100 rows shown"
    assert legend_of(ax) == ["a (30 of 50)", "b (30 of 50)"]
    ax = plot_embedding_projection(projection, np.arange(100.0))
    np.testing.assert_allclose(ax.collections[0].get_array(), projection.rows)
    with pytest.raises(ValueError, match="so method, seed would change nothing"):
        plot_embedding_projection(projection, method="umap", seed=3)
    with pytest.raises(ValueError, match="labels has 60 entries, but X has 100 rows"):
        plot_embedding_projection(projection, labels[:60])


def test_labels_that_can_be_read_once():
    ax = plot_embedding_projection(noise(), (name for name in ["a", "b"] * 50))
    assert legend_of(ax) == ["a (50)", "b (50)"]


def test_on_axes_of_the_caller():
    _, axes = plt.subplots(1, 2, sharex=True, sharey=True)
    projection = project_embeddings(noise())
    for ax in axes:
        assert plot_embedding_projection(projection, ax=ax) is ax
    axes[0].figure.canvas.draw()


# ---------------------------------------------------------------- what is wrong


def changed(row, value, rows=100):
    x = noise(rows)
    x[row] = value
    return x


@pytest.mark.parametrize(
    ("x", "options", "error", "message"),
    [
        (changed(7, np.nan), {}, ValueError, "NaN or infinity in row 7$"),
        (changed(7, -np.inf), {}, ValueError, "NaN or infinity in row 7$"),
        (changed([3, 7], 0), {}, ValueError, "only zeros in row 3, 7, and"),
        (changed(range(9), 0), {}, ValueError, "row 0, 1, 2, 3, 4 and 4 more"),
        (np.ones((9, 4)), {}, ValueError, "all 9 rows point in the same direction"),
        (np.ones((9, 4)), {"metric": "euclidean"}, ValueError, "all 9 rows are equal"),
        (noise()[0], {}, ValueError, r"a row for each vector, got shape \(8,\)"),
        (noise(2), {}, ValueError, "at least 3 rows and 2 columns"),
        (noise(9, 1), {}, ValueError, "at least 3 rows and 2 columns"),
        ([["a", "b"]] * 9, {}, TypeError, "real numbers"),
        (noise() * 1j, {}, TypeError, "real numbers"),
        (noise(), {"method": "lda"}, ValueError, "method must be one of"),
        (noise(), {"metric": "l1"}, ValueError, "metric must be"),
        (noise(), {"max_points": 2}, ValueError, "max_points"),
        (noise(), {"seed": 0.5}, TypeError, "seed"),
        (noise(), {"labels": ["a"] * 99}, ValueError, "99 entries, but X has 100"),
        (noise(), {"labels": [np.inf] * 100}, ValueError, "infinity in row 0, 1"),
        (noise(5), {"method": "tsne"}, ValueError, "perplexity=30 needs more than 30"),
        (
            noise(),
            {"method_options": {"metric": "l1"}},
            ValueError,
            "cannot set metric",
        ),
        (noise(10), {"trustworthiness": True}, ValueError, "needs 11 to 20000 points"),
        (noise(), {"colour": "red"}, TypeError, "unknown option: colour"),
    ],
)
def test_what_is_wrong_is_named_and_no_figure_is_made(x, options, error, message):
    with pytest.raises(error, match=message):
        plot_embedding_projection(x, **options)
    assert not plt.get_fignums()


def test_a_wrong_row_outside_of_the_sample_is_found():
    x = noise(1000)
    outside = np.setdiff1d(np.arange(1000), project_embeddings(x, max_points=10).rows)
    x[outside[0]] = np.nan
    with pytest.raises(ValueError, match=f"row {outside[0]}$"):
        project_embeddings(x, max_points=10)


def test_a_table_is_checked_in_parts(monkeypatch):
    from .. import _embedding

    monkeypatch.setattr(_embedding, "_CHECKED_AT_ONCE", 24)
    with pytest.raises(ValueError, match="in row 98$"):
        project_embeddings(changed(98, np.nan))
    expected = noise()
    monkeypatch.undo()
    assert project_embeddings(expected).points.shape == (100, 2)


def test_zeros_are_fine_when_the_length_counts():
    projection = project_embeddings(changed(7, 0), metric="euclidean")
    assert np.isfinite(projection.points).all()


def test_a_sparse_matrix():
    from scipy import sparse

    with pytest.raises(TypeError, match="TruncatedSVD"):
        project_embeddings(sparse.csr_matrix(noise()))


def test_fewer_points_for_tsne():
    options = {"method": "tsne", "method_options": {"perplexity": 3}}
    assert project_embeddings(noise(5), **options).points.shape == (5, 2)


def test_umap_that_is_not_installed_is_an_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)
    with pytest.raises(ImportError, match="pip install umap-learn"):
        plot_embedding_projection(noise(), method="umap")
    assert not plt.get_fignums()


def test_umap_gets_the_metric_the_seed_and_one_job(monkeypatch):
    given = {}

    class UMAP:
        def __init__(self, **options):
            given.update(options)

        def fit_transform(self, X):
            return X[:, :2]

    fake = type(sys)("umap")
    fake.UMAP = UMAP
    monkeypatch.setitem(sys.modules, "umap", fake)
    options = {"method": "umap", "seed": 4, "method_options": {"min_dist": 0.3}}
    ax = plot_embedding_projection(noise(), **options)
    assert given == {
        "n_components": 2,
        "metric": "cosine",
        "random_state": 4,
        "n_jobs": 1,
        "min_dist": 0.3,
    }
    assert (ax.get_xlabel(), len(ax.get_xticks())) == ("UMAP 1", 0)
    with pytest.raises(ValueError, match="n_neighbors=15 needs more than 15 points"):
        project_embeddings(noise(15), method="umap")


def test_the_import_brings_nothing_new():
    code = (
        "import sys, scikitplot.api.decomposition._embedding; "
        "print([m for m in ('umap', 'sklearn.manifold') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().endswith("[]")


def test_the_result_is_a_named_tuple():
    projection = project_embeddings(noise())
    assert isinstance(projection, EmbeddingProjection)
    points, rows, n_rows, *_ = projection
    assert points.shape == (n_rows, 2)
    assert rows.tolist() == list(range(100))
