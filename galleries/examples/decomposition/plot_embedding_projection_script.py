"""
plot_embedding_projection with examples
=======================================

An example showing the :py:func:`~scikitplot.api.decomposition.plot_embedding_projection` function
used to find two typical faults in a corpus: pieces that are nearly empty, and
the same text many times.
"""

# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

# %%
# Make a small corpus
# ------------------------
#
# Three subjects, as somebody wants to search them. Two things went wrong when
# the files were read: page numbers became pieces of their own, and a cookie
# notice was read again with every web page.

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

import scikitplot as sp

rng = np.random.default_rng(0)
words = {
    "law": "court judge law contract party claim appeal rule right duty".split(),
    "sport": "team goal match player coach league win season ball score".split(),
    "music": "song band album guitar concert melody singer drum chord tour".split(),
}
usual = "the of and to in is that for it with on as was by at from".split()

texts, sources = [], []
for subject, count in {"law": 300, "sport": 250, "music": 200}.items():
    for _ in range(count):
        piece = [*rng.choice(words[subject], 12), *rng.choice(usual, 12)]
        texts.append(" ".join(rng.permutation(piece)))
        sources.append(subject)
for number in range(40):
    texts.append(f"page {number + 1}")
    sources.append("law")
for _ in range(60):
    texts.append("we use cookies to make the site better for you accept all")
    sources.append("music")

# %%
# Give each piece a vector
# ------------------------
#
# Any embedding model does. This one needs no download.

vectors = TruncatedSVD(20, random_state=0).fit_transform(
    TfidfVectorizer().fit_transform(texts)
)

# %%
# Look at it
# ------------------------
#
# The three subjects are there. But a part of "law" and a part of "music" stand
# far away from the rest: these are the two faults.

ax = sp.decomposition.plot_embedding_projection(vectors, sources, method="tsne")

# %%
# Find the rows
# ------------------------
#
# :py:func:`~scikitplot.api.decomposition.project_embeddings` returns the same
# points as numbers, with the row of each one. The plot takes them in place of
# the vectors, so t-SNE does not run again for another colour. Here the colour is
# the number of letters: the page numbers are the darkest group.

projection = sp.decomposition.project_embeddings(vectors, sources, method="tsne")
letters = np.array([len(text) for text in texts], dtype=float)
ax = sp.decomposition.plot_embedding_projection(
    projection, letters, title="Number of letters"
)

# %%
# The same text many times lies on one spot.

same, times = np.unique(texts, return_counts=True)
print(times.max(), "times:", same[times.argmax()])

# %%
# The same with PCA
# ------------------------
#
# PCA is faster, and its distances mean something. But two axes have no room for
# five groups: both faults lie on top of each other in the middle. The axes warn
# of it, because they show less than half of the variance.

ax = sp.decomposition.plot_embedding_projection(vectors, sources)

# %%
#
# .. tags::
#
#    model-workflow: corpus
#    plot-type: scatter
#    plot-type: PCA
#    level: beginner
#    purpose: showcase
