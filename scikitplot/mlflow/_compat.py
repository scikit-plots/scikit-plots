# scikitplot/mlflow/_compat.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
_compat.

MLflow import, version and API-shape compatibility.

Notes
-----
**User notes.** scikit-plots declares no lower bound on MLflow (``pip install
scikit-plots[mlflow]`` accepts any release). Releases older than
:data:`_TESTED_MLFLOW_MIN` are allowed but not tested; the first time one is
used, a ``logging`` warning on the ``scikitplot.mlflow._compat`` logger names
the known cause of failure and the fix. Silence it with
``logging.getLogger("scikitplot.mlflow._compat").setLevel(logging.ERROR)``.

**Developer notes.** The floor is measured, not assumed: each release was
installed with the dependencies of its own release date (``uv pip install
--exclude-newer``), then the unit suite and a real managed server ran
(``maintenances/mlflow/_maintenance/tools/probe_security.py --live``).
2.8.0 to 3.18 pass; 2.0 to 2.7 start their server launcher (``gunicorn``, or
``waitress-serve`` on Windows) from ``PATH``, which
:func:`scikitplot.mlflow.interpreter_scripts_env` (applied by ``spawn_server``
for those releases) provides; 1.x cannot run as ``python -m mlflow``.
Raise :data:`_TESTED_MLFLOW_MIN` only with such evidence (``HISTORY.md``).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import re
import threading
from typing import Any, Callable

logger = logging.getLogger(__name__)

from ._custom import get_provider
from ._errors import MlflowNotInstalledError

__all__ = [
    "import_mlflow",
    "resolve_download_artifacts",
]

#: Oldest MLflow release the compatibility sweep covers (see module notes).
_TESTED_MLFLOW_MIN: tuple[int, int, int] = (2, 8, 0)

#: Distributions that provide the ``mlflow`` module.
_MLFLOW_DISTRIBUTIONS: tuple[str, ...] = ("mlflow", "mlflow-skinny")

_RELEASE_RE = re.compile(r"^\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?")
_WARNED: set[str] = set()
_WARNED_LOCK = threading.Lock()


def _parse_release(version: str) -> tuple[int, int, int] | None:
    """
    Read the release numbers at the start of a version string.

    Parameters
    ----------
    version : str
        For example ``"2.7.1"``, ``"3.0.0rc1"``, ``"2.10.0.dev0"`` or ``"3"``.

    Returns
    -------
    tuple of int or None
        ``(major, minor, micro)``, missing parts as 0; ``None`` when the
        string does not start with a number.

    Notes
    -----
    A pre-release counts as its release (``3.0.0rc1`` is ``(3, 0, 0)``):
    the warning is about known failures of older lines, not about ordering.
    """
    match = _RELEASE_RE.match(str(version))
    if match is None:
        return None
    return tuple(int(part or 0) for part in match.groups())  # type: ignore[return-value]


def _installed_mlflow_version() -> str | None:
    """
    Return the installed MLflow version from package metadata, or ``None``.

    Returns
    -------
    str or None
        The version of the first installed distribution of
        :data:`_MLFLOW_DISTRIBUTIONS`; ``None`` when none is installed.

    Notes
    -----
    Reads metadata only: MLflow is not imported, so this is cheap and safe
    before :func:`scikitplot.mlflow.spawn_server`, which runs MLflow in a
    subprocess.
    """
    for name in _MLFLOW_DISTRIBUTIONS:
        version = _distribution_version(name)
        if version is not None:
            return version
    return None


def _distribution_version(name: str) -> str | None:
    """Return the installed version of distribution *name*, or ``None``."""
    from importlib import metadata  # noqa: PLC0415

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _untested_reason(release: tuple[int, int, int]) -> str:
    if release < (2, 0, 0):
        return (
            "MLflow 1.x cannot run as `python -m mlflow` (it has no "
            "mlflow.__main__), which scikit-plots uses to start a managed server "
            "and to read `mlflow server --help`; a session against an existing "
            "tracking server may still work."
        )
    return (
        "MLflow before 2.8 starts its server launcher (`gunicorn`, or "
        "`waitress-serve` on Windows) from PATH; spawn_server() therefore puts "
        "this interpreter's scripts folder first on the server's PATH "
        "(interpreter_scripts_env), which fixes a managed server started from "
        "an environment that is not activated. Other behaviour is untested."
    )


def _warn_if_untested_mlflow(version: str | None = None) -> str | None:
    """
    Log a warning, once per version, when MLflow is older than tested.

    Parameters
    ----------
    version : str or None, default=None
        Version to check; ``None`` reads :func:`_installed_mlflow_version`.

    Returns
    -------
    str or None
        The warning text when *version* is older than
        :data:`_TESTED_MLFLOW_MIN` (also on later calls, when it is no longer
        logged), else ``None``. ``None`` too when no version is known or it
        does not start with a number (logged at DEBUG).

    Notes
    -----
    Never raises and never blocks: older releases are allowed, and the user
    decides. Thread-safe; logs each version once per process.
    """
    if version is None:
        version = _installed_mlflow_version()
    if version is None:
        return None
    release = _parse_release(version)
    if release is None:
        logger.debug("MLflow version %r is not numeric; not checked.", version)
        return None
    if release >= _TESTED_MLFLOW_MIN:
        return None
    floor = ".".join(map(str, _TESTED_MLFLOW_MIN))
    message = (
        f"MLflow {version} is older than {floor}, the oldest version "
        f"scikit-plots tests. {_untested_reason(release)} "
        f'To use a tested version: pip install -U "mlflow>={floor}".'
    )
    with _WARNED_LOCK:
        first = version not in _WARNED
        _WARNED.add(version)
    if first:
        logger.warning(message)
    return message


def import_mlflow() -> Any:
    """
    Import MLflow lazily with a user-friendly error.

    Returns
    -------
    module
        Imported `mlflow` module.

    Raises
    ------
    MlflowNotInstalledError
        If MLflow is not installed.
    """
    provider = get_provider()
    if provider is not None:
        return provider.module

    spec = importlib.util.find_spec("mlflow")
    if spec is None:
        raise MlflowNotInstalledError(
            "MLflow is not installed. Install it via one of:\n"
            "  - pip install mlflow\n"
            "  - pip install scikitplot[mlflow]  (if you define an extra)\n"
        )
    module = importlib.import_module("mlflow")
    _warn_if_untested_mlflow(getattr(module, "__version__", None) or None)
    return module


def _import_yaml(feature: str = "YAML support") -> Any:
    """
    Import PyYAML lazily, reporting only a truly missing package as missing.

    Parameters
    ----------
    feature : str, default="YAML support"
        Short label for the feature that needs PyYAML, used in the message.

    Returns
    -------
    module
        Imported ``yaml`` module.

    Raises
    ------
    ImportError
        If PyYAML is not installed.  The original
        :class:`ModuleNotFoundError` is chained.
    Exception
        Any other error raised while importing an installed but broken
        PyYAML propagates unchanged.

    Notes
    -----
    User note: install the optional dependency with ``pip install pyyaml``.

    Developer note: a bare ``except Exception`` would relabel a broken
    install (for example a failing C extension) as "not installed" and hide
    the real cause, so only a :class:`ModuleNotFoundError` whose ``name`` is
    ``yaml`` is translated.
    """
    try:
        return importlib.import_module("yaml")
    except ModuleNotFoundError as e:
        if e.name != "yaml":
            raise
        raise ImportError(
            f"{feature} requires PyYAML. Install via: pip install pyyaml"
        ) from e


def resolve_download_artifacts(
    mlflow_module: Any, *, client: Any | None = None
) -> Callable[..., str]:
    """
    Resolve a canonical artifact download function across MLflow versions.

    Parameters
    ----------
    mlflow_module : module
        Imported `mlflow` module.
    client : Any or None, default=None
        Optional MLflow client bound to the desired tracking URI. If provided, it will be
        used for fallback APIs to avoid accidentally downloading from a different server.

    Returns
    -------
    callable
        A callable compatible with `mlflow.artifacts.download_artifacts(...)`.

    Raises
    ------
    AttributeError
        If no supported artifact download API is found.

    Notes
    -----
    Preference order is deterministic:
    1) `mlflow.artifacts.download_artifacts` (public modern API)
    2) `client.download_artifacts` (session-bound)
    3) `MlflowClient.download_artifacts` (legacy, constructed without explicit URI)
    """
    # Preferred, documented modern API.
    if hasattr(mlflow_module, "artifacts") and hasattr(
        mlflow_module.artifacts, "download_artifacts"
    ):
        return mlflow_module.artifacts.download_artifacts  # type: ignore[return-value]

    # Fallback: use the provided client first.
    if client is not None and hasattr(client, "download_artifacts"):

        def _dl(
            *, run_id: str, artifact_path: str, dst_path: str | None = None, **_: Any
        ) -> str:
            return client.download_artifacts(run_id, artifact_path, dst_path)  # type: ignore[misc]

        return _dl

    # Last resort: older API existed on MlflowClient.
    if hasattr(mlflow_module, "tracking") and hasattr(
        mlflow_module.tracking, "MlflowClient"
    ):
        legacy = mlflow_module.tracking.MlflowClient()
        if hasattr(legacy, "download_artifacts"):

            def _dl2(
                *,
                run_id: str,
                artifact_path: str,
                dst_path: str | None = None,
                **_: Any,
            ) -> str:
                return legacy.download_artifacts(run_id, artifact_path, dst_path)  # type: ignore[misc]

            return _dl2

    raise AttributeError(
        "No supported artifact download API found in this MLflow installation. "
        "Expected mlflow.artifacts.download_artifacts or MlflowClient.download_artifacts."
    )
