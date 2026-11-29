"""
Version floors of the ``[mcp]`` extra, for the tests that need it.

A test module that needs the server tier skips with
``pytest.importorskip("pydantic", minversion=PYDANTIC_MIN)`` instead of
failing to collect on a base install. The floors here must equal those the
extra declares in ``pyproject.toml`` (``test_mcp_import_surface`` checks
that), so a version the package refuses is never tested as if supported.
"""

#: ``pydantic>=2,<3`` in the ``[mcp]`` extra.
PYDANTIC_MIN = "2"

#: ``starlette>=0.40`` in the ``[mcp]`` extra.
STARLETTE_MIN = "0.40"
