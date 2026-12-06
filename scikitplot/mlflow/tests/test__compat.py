# scikitplot/mlflow/tests/test__compat.py
#
# Authors: The scikit-plots developers
# SPDX-License-Identifier: BSD-3-Clause

"""
Canonical tests for scikitplot.mlflow._compat.

Naming convention: test__<module_name>.py

Covers
------
- import_mlflow             : returns module via active provider, returns real mlflow
                               when installed, raises MlflowNotInstalledError when absent
- resolve_download_artifacts : prefers mlflow.artifacts.download_artifacts (modern),
                               falls back to session-bound client.download_artifacts,
                               falls back to legacy MlflowClient.download_artifacts,
                               raises AttributeError when no API is available

Notes
-----
All tests are pure-Python.  MLflow is mocked throughout so the suite runs
without a real MLflow installation.  Global provider state is reset per test.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import pytest

from scikitplot.mlflow._compat import import_mlflow, resolve_download_artifacts
from scikitplot.mlflow._custom import MlflowProvider, set_provider
from scikitplot.mlflow._errors import MlflowNotInstalledError


# ---------------------------------------------------------------------------
# Fixture: reset provider state before each test
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_provider() -> None:
    set_provider(None)
    yield
    set_provider(None)


# ---------------------------------------------------------------------------
# Module stubs
# ---------------------------------------------------------------------------


def _modern_mod() -> Any:
    """MLflow module stub with the modern artifacts.download_artifacts API."""

    class Artifacts:
        @staticmethod
        def download_artifacts(
            run_id: str, artifact_path: str, dst_path: Optional[str] = None
        ) -> str:
            return f"/modern/{run_id}/{artifact_path}"

    mod = types.ModuleType("mlflow")
    mod.artifacts = Artifacts()  # type: ignore[attr-defined]
    return mod


def _legacy_mod() -> Any:
    """MLflow module stub without artifacts namespace; has MlflowClient."""

    class LegacyClient:
        def download_artifacts(
            self, run_id: str, path: str, dst: Optional[str] = None
        ) -> str:
            return f"/legacy/{run_id}/{path}"

    mod = types.ModuleType("mlflow")
    mod.tracking = types.SimpleNamespace(MlflowClient=LegacyClient)  # type: ignore[attr-defined]
    return mod


def _bare_mod() -> Any:
    """MLflow module stub with no download API at all."""
    return types.ModuleType("mlflow")


class _BoundClient:
    """Session-bound client stub."""

    def download_artifacts(
        self, run_id: str, artifact_path: str, dst_path: Optional[str] = None
    ) -> str:
        return f"/client/{run_id}/{artifact_path}"


# ===========================================================================
# import_mlflow
# ===========================================================================


class TestImportMlflow:
    """Tests for import_mlflow()."""

    def test_returns_provider_module_when_set(self) -> None:
        """When a provider is active, import_mlflow must return its module."""
        fake_mod = types.ModuleType("mlflow_fake")
        fake_mod.__version__ = "9.9.9"  # type: ignore[attr-defined]
        provider = MlflowProvider(module=fake_mod)
        set_provider(provider)
        result = import_mlflow()
        assert result is fake_mod

    def test_returns_real_mlflow_when_no_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a provider, import_mlflow must return the real mlflow module."""
        fake_mlflow = types.ModuleType("mlflow")
        fake_mlflow.__version__ = "2.0.0"  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())
        result = import_mlflow()
        assert result is fake_mlflow

    def test_raises_when_mlflow_not_installed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a provider and without mlflow installed, must raise."""
        monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
        # Remove mlflow from sys.modules to prevent accidental success
        monkeypatch.setitem(sys.modules, "mlflow", None)  # type: ignore[assignment]
        with pytest.raises(MlflowNotInstalledError):
            import_mlflow()

    def test_provider_takes_precedence_over_installed_mlflow(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Provider module must be returned even if real mlflow is also importable."""
        real_mlflow = types.ModuleType("mlflow")
        real_mlflow.__version__ = "2.0.0"  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "mlflow", real_mlflow)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())

        custom_mod = types.ModuleType("mlflow_custom")
        provider = MlflowProvider(module=custom_mod)
        set_provider(provider)

        result = import_mlflow()
        assert result is custom_mod
        assert result is not real_mlflow

    def test_error_message_contains_pip_hint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Error message must guide the user to install MLflow."""
        monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
        monkeypatch.setitem(sys.modules, "mlflow", None)  # type: ignore[assignment]
        with pytest.raises(MlflowNotInstalledError, match="pip install mlflow"):
            import_mlflow()


# ===========================================================================
# resolve_download_artifacts
# ===========================================================================


class TestResolveDownloadArtifacts:
    """Tests for resolve_download_artifacts() preference order."""

    def test_prefers_modern_artifacts_api(self) -> None:
        """Priority 1: mlflow.artifacts.download_artifacts must be used when present."""
        fn = resolve_download_artifacts(_modern_mod())
        result = fn(run_id="r1", artifact_path="model/MLmodel")
        assert result == "/modern/r1/model/MLmodel"

    def test_modern_api_ignores_provided_client(self) -> None:
        """Even if a client is given, the modern API takes precedence."""
        client = _BoundClient()
        fn = resolve_download_artifacts(_modern_mod(), client=client)
        result = fn(run_id="r2", artifact_path="metrics.json")
        assert result.startswith("/modern/")

    def test_falls_back_to_provided_client(self) -> None:
        """Priority 2: session-bound client.download_artifacts when modern API absent."""
        fn = resolve_download_artifacts(_bare_mod(), client=_BoundClient())
        result = fn(run_id="r", artifact_path="p")
        assert result == "/client/r/p"

    def test_client_fallback_uses_keyword_args(self) -> None:
        """The client fallback wrapper must honour run_id= and artifact_path= kwargs."""
        received: dict = {}

        class C:
            def download_artifacts(
                self, run_id: str, artifact_path: str, dst_path: Optional[str] = None
            ) -> str:
                received.update({"run_id": run_id, "artifact_path": artifact_path})
                return "/c/x"

        fn = resolve_download_artifacts(_bare_mod(), client=C())
        fn(run_id="abc", artifact_path="xyz")
        assert received == {"run_id": "abc", "artifact_path": "xyz"}

    def test_falls_back_to_legacy_mlflow_client(self) -> None:
        """Priority 3: legacy MlflowClient.download_artifacts when no modern API or client."""
        fn = resolve_download_artifacts(_legacy_mod())
        result = fn(run_id="r", artifact_path="a/b")
        assert result == "/legacy/r/a/b"

    def test_raises_when_no_api_available(self) -> None:
        """Must raise AttributeError when no download API can be resolved."""
        with pytest.raises(AttributeError, match="No supported artifact download API"):
            resolve_download_artifacts(_bare_mod(), client=None)

    def test_error_message_names_both_apis(self) -> None:
        """Error message must mention both modern and legacy API names."""
        with pytest.raises(AttributeError, match="download_artifacts"):
            resolve_download_artifacts(_bare_mod(), client=None)

    def test_returned_callable_is_callable(self) -> None:
        """resolve_download_artifacts must return a callable in all success paths."""
        assert callable(resolve_download_artifacts(_modern_mod()))
        assert callable(resolve_download_artifacts(_bare_mod(), client=_BoundClient()))
        assert callable(resolve_download_artifacts(_legacy_mod()))

    def test_dst_path_forwarded_by_client_wrapper(self) -> None:
        """Optional dst_path kwarg must be forwarded to the client."""
        received: dict = {}

        class C:
            def download_artifacts(
                self, run_id: str, artifact_path: str, dst_path: Optional[str] = None
            ) -> str:
                received["dst_path"] = dst_path
                return "/x"

        fn = resolve_download_artifacts(_bare_mod(), client=C())
        fn(run_id="r", artifact_path="p", dst_path="/tmp/out")
        assert received["dst_path"] == "/tmp/out"

    def test_dst_path_defaults_to_none_in_client_wrapper(self) -> None:
        received: dict = {}

        class C:
            def download_artifacts(
                self, run_id: str, artifact_path: str, dst_path: Optional[str] = None
            ) -> str:
                received["dst_path"] = dst_path
                return "/x"

        fn = resolve_download_artifacts(_bare_mod(), client=C())
        fn(run_id="r", artifact_path="p")
        assert received["dst_path"] is None


# ===========================================================================
# Module structure
# ===========================================================================


class TestModuleStructure:
    """Tests for public API surface of _compat."""

    def test_all_exports_present(self) -> None:
        import scikitplot.mlflow._compat as m
        assert set(m.__all__) == {"import_mlflow", "resolve_download_artifacts"}


# ===========================================================================
# _import_yaml: only a missing PyYAML is reported as missing
# ===========================================================================


class TestImportYaml:
    """_import_yaml translates only a missing ``yaml`` package."""

    def test_returns_module_when_installed(self) -> None:
        from scikitplot.mlflow._compat import _import_yaml

        fake = types.ModuleType("yaml")
        with patch("importlib.import_module", return_value=fake):
            assert _import_yaml() is fake

    def test_missing_yaml_becomes_import_error_with_feature(self) -> None:
        from scikitplot.mlflow._compat import _import_yaml

        missing = ModuleNotFoundError("No module named 'yaml'", name="yaml")
        with patch("importlib.import_module", side_effect=missing):
            with pytest.raises(ImportError, match="YAML customization requires"):
                _import_yaml("YAML customization")

    def test_broken_dependency_of_yaml_propagates(self) -> None:
        from scikitplot.mlflow._compat import _import_yaml

        inner = ModuleNotFoundError("No module named '_yaml_dep'", name="_yaml_dep")
        with patch("importlib.import_module", side_effect=inner):
            with pytest.raises(ModuleNotFoundError) as info:
                _import_yaml()
        assert info.value is inner

    def test_other_import_failure_propagates(self) -> None:
        from scikitplot.mlflow._compat import _import_yaml

        broken = RuntimeError("C extension failed to initialise")
        with patch("importlib.import_module", side_effect=broken):
            with pytest.raises(RuntimeError, match="C extension"):
                _import_yaml()


# ===========================================================================
# Untested (old) MLflow versions: allowed, warned about once
# ===========================================================================


class TestUntestedMlflowWarning:
    """``_warn_if_untested_mlflow``: no install floor, a logged explanation instead."""

    @pytest.fixture(autouse=True)
    def _fresh(self):
        import scikitplot.mlflow._compat as compat

        saved = set(compat._WARNED)
        compat._WARNED.clear()
        yield compat
        compat._WARNED.clear()
        compat._WARNED.update(saved)

    @pytest.mark.parametrize(
        ("text", "release"),
        [("2.7.1", (2, 7, 1)), ("3.0.0rc1", (3, 0, 0)), ("2.10.0.dev0", (2, 10, 0)),
         ("3", (3, 0, 0)), (" v2.8", (2, 8, 0)), ("dev", None), ("", None)],
    )
    def test_parse_release(self, _fresh, text, release) -> None:
        assert _fresh._parse_release(text) == release

    @pytest.mark.parametrize("version", ["2.8.0", "2.8.1", "2.10.0", "3.0.0rc1", "3.18.0", "10.0"])
    def test_tested_versions_are_silent(self, _fresh, version, caplog) -> None:
        with caplog.at_level("WARNING", logger="scikitplot.mlflow._compat"):
            assert _fresh._warn_if_untested_mlflow(version) is None
        assert caplog.records == []

    def test_2x_before_2_8_names_the_path_cause_once(self, _fresh, caplog) -> None:
        with caplog.at_level("WARNING", logger="scikitplot.mlflow._compat"):
            first = _fresh._warn_if_untested_mlflow("2.7.1")
            again = _fresh._warn_if_untested_mlflow("2.7.1")
        assert first == again and "gunicorn" in first and "PATH" in first
        assert 'pip install -U "mlflow>=2.8.0"' in first
        assert [r.getMessage() for r in caplog.records] == [first]  # logged once

    def test_1x_names_the_module_cause(self, _fresh) -> None:
        text = _fresh._warn_if_untested_mlflow("1.30.1")
        assert "python -m mlflow" in text and "mlflow.__main__" in text

    def test_unknown_or_missing_version_is_silent(self, _fresh, monkeypatch, caplog) -> None:
        monkeypatch.setattr(_fresh, "_installed_mlflow_version", lambda: None)
        with caplog.at_level("WARNING", logger="scikitplot.mlflow._compat"):
            assert _fresh._warn_if_untested_mlflow() is None
            assert _fresh._warn_if_untested_mlflow("nightly") is None
        assert caplog.records == []

    def test_reads_installed_metadata_without_importing(self, _fresh, monkeypatch) -> None:
        from importlib import metadata

        def fake_version(name):
            if name == "mlflow-skinny":
                return "2.5.0"
            raise metadata.PackageNotFoundError(name)

        monkeypatch.setattr(metadata, "version", fake_version)
        assert _fresh._installed_mlflow_version() == "2.5.0"
        assert "2.5.0" in _fresh._warn_if_untested_mlflow()

    def test_import_mlflow_checks_the_imported_version(self, _fresh, monkeypatch, caplog) -> None:
        fake = types.ModuleType("mlflow")
        fake.__version__ = "2.6.0"
        monkeypatch.setattr(_fresh.importlib.util, "find_spec", lambda name: object())
        monkeypatch.setattr(_fresh.importlib, "import_module", lambda name: fake)
        set_provider(None)
        with caplog.at_level("WARNING", logger="scikitplot.mlflow._compat"):
            assert import_mlflow() is fake
        assert any("MLflow 2.6.0" in r.getMessage() for r in caplog.records)

    def test_concurrent_calls_log_once(self, _fresh, caplog) -> None:
        import threading

        start = threading.Barrier(8)

        def call() -> None:
            start.wait(10)
            _fresh._warn_if_untested_mlflow("2.1.0")

        with caplog.at_level("WARNING", logger="scikitplot.mlflow._compat"):
            threads = [threading.Thread(target=call) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(10)
        assert len([r for r in caplog.records if "2.1.0" in r.getMessage()]) == 1
