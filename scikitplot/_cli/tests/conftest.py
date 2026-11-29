"""
Shared fixtures for the ``scikitplot._cli`` tests.

Notes
-----
**Developer notes.** In a partial distribution (``libs/``) some commands
need a part that is deliberately not installed (``show-config`` needs
``scikitplot.config``). The ``pytest_partial`` plugin of ``libs/_tools``
reports such a test as skipped, but only when the test ends with the
``ModuleNotFoundError`` for that part. Both frontends' ``run`` now turn a
``CliError`` into an exit code (``errors.report``), so the error no longer
reached the test. :func:`_reraise_missing_parts` gives the plugin its
exception back, and only for that case: in a partial distribution, a
``CliError`` raised from a ``ModuleNotFoundError`` for a ``scikitplot``
part that is not installed propagates instead of being reported. Everywhere
else, the full distribution included, nothing is patched.
"""

import contextlib
import io
import sys
from importlib import util

import pytest

#: Modules that bind ``errors.report`` by name and call it for a CliError.
_REPORTERS = (
    "scikitplot._cli.app",
    "scikitplot._cli._frontends._argparse",
    "scikitplot._cli._frontends._click",
)


@contextlib.contextmanager
def capture_stdout():
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        yield buf
    finally:
        sys.stdout = old


def _absent_part(exc):
    """Return the name of an absent ``scikitplot`` part ``exc`` comes from, or None."""
    seen = set()
    stack = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ModuleNotFoundError):
            package, _, rest = (current.name or "").partition(".")
            if package == "scikitplot" and rest:
                part = f"scikitplot.{rest.split('.', 1)[0]}"
                try:
                    if util.find_spec(part) is None:
                        return part
                except (ImportError, ValueError):
                    return part
        stack.extend((current.__cause__, current.__context__))
    return None


def _is_partial():
    """Return whether only partial distributions of scikit-plots are installed."""
    try:
        from scikitplot import _distributions  # noqa: PLC0415
    except ImportError:
        return False
    return _distributions.flavor() == "partial"


@pytest.fixture(autouse=True)
def _reraise_missing_parts(monkeypatch):
    """In a partial distribution, let a missing-part CliError reach the test."""
    if not _is_partial():
        yield
        return
    from scikitplot._cli import errors  # noqa: PLC0415

    original = errors.report

    def report(exc, stream=None):
        if _absent_part(exc) is not None:
            raise exc
        return original(exc, stream)

    for name in _REPORTERS:
        if name.endswith("_click") and util.find_spec("click") is None:
            continue
        module = __import__(name, fromlist=["report"])
        monkeypatch.setattr(module, "report", report)
    yield
