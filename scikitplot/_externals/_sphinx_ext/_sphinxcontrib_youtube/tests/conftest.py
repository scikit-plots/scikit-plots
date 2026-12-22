"""Pytest configuration."""

from pathlib import Path

import pytest
import sphinx

# scikit-plots local patch: the whole suite was unrunnable.
#
# Sphinx's `app`, `status` and `warning` fixtures ship in
# `sphinx.testing.fixtures`, which was registered here via `pytest_plugins`
# -- but the line was commented out, so every test errored at setup with
# "fixture 'app' not found". A test suite that cannot execute reports no
# failures, which reads exactly like a passing suite in CI.
#
# `pytest_plugins` is only honoured in a *rootdir* conftest on modern pytest,
# and this one is nested, so re-enabling that line would not have worked
# either. Importing the fixtures directly is the supported way to make them
# available from a nested conftest.
from sphinx.testing.fixtures import *  # noqa: F401,F403,E402
from sphinx.util.docutils import docutils_namespace  # noqa: E402


@pytest.fixture(scope="session")
def rootdir():
    """Get the root directory for the whole test session."""
    root = Path(__file__).parent.absolute() / "roots"
    if sphinx.version_info < (7, 2):
        from sphinx.testing.path import path  # the path type of that time

        return path(root)
    return root


@pytest.fixture(autouse=True)
def _nodes_are_unregistered():
    """Take back the node classes of a build; ``app`` does not before Sphinx 7.2."""
    with docutils_namespace():
        yield
