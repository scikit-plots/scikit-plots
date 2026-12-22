"""Model endpoints for tests that exercise one server helper directly."""

from __future__ import annotations

from dataclasses import replace


def serving(app, *models, **changes):
    """Return the deployment's default endpoints, accepting *models* as well.

    A route always authorises the model first; a test that calls a helper
    directly names the model it means instead.
    """
    return tuple(
        replace(e, catalog=None, static_models=models or e.models(), **changes)
        for e in app._default_endpoints()
    )
