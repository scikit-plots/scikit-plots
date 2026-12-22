# skplt_ext/autodoc_extension.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Document a type alias such as ``dict[str, Any]`` as the plain data it is.

Notes
-----
**User note** -- Without this the page of ``scikitplot.corpus.MetadataDict``
is empty and no link to it works.

**Developer note** -- ``numpydoc`` offers a call signature for everything
that is callable and has a docstring. ``dict[str, Any]`` is both, through
``dict``. Sphinx 9 keeps no signature for data, fails to store the offered
one, and drops the whole description. The first answer to
``autodoc-process-signature`` counts, so this handler answers for data before
``numpydoc`` is asked: no signature. Sphinx ignores an answer that is not
text, so an instance with a signature of its own keeps it.
"""


def no_signature_for_data(app, what, name, obj, options, args, retann):
    """Answer for data that there is no signature; leave everything else to the next handler."""
    return (None, None) if what == "data" else None


def setup(app):
    """Connect the handler before ``numpydoc``, whose priority is the default 500."""
    app.connect("autodoc-process-signature", no_signature_for_data, priority=400)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
