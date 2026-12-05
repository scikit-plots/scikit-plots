# from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ContextManager, Mapping

from ._config import ServerConfig, SessionConfig
from ._facade import ArtifactsFacade, ModelsFacade

# Mirrors the runtime module; the package __init__ aggregates it.
__all__ = [
    "MlflowHandle",
    "session",
    "session_from_file",
    "session_from_toml",
]

@dataclass
class MlflowHandle:
    _mlflow_module: Any
    _tracking_uri: str
    _registry_uri: str | None
    _ui_url: str
    _client: Any
    _artifacts: ArtifactsFacade
    _models: ModelsFacade
    server: Any = ...
    version: Any | None = ...
    experiment_name: str | None = ...
    default_run_name: str | None = ...
    default_run_tags: Mapping[str, str] | None = ...

    @property
    def mlflow_module(self) -> Any: ...
    @property
    def tracking_uri(self) -> str: ...
    @property
    def registry_uri(self) -> str | None: ...
    @property
    def ui_url(self) -> str: ...
    @property
    def client(self) -> Any: ...
    @property
    def artifacts(self) -> ArtifactsFacade: ...
    @property
    def models(self) -> ModelsFacade: ...
    def __getattr__(self, name: str) -> Any: ...
    def start_run(self, *args: Any, **kwargs: Any) -> ContextManager[Any]: ...

def session(
    *,
    config: SessionConfig | None = ...,
    server: ServerConfig | None = ...,
    start_server: bool = ...,
) -> ContextManager[MlflowHandle]: ...
def session_from_toml(
    toml_path: str | Path,
    *,
    profile: str = ...,
) -> ContextManager[MlflowHandle]: ...
def session_from_file(
    config_path: str | Path,
    *,
    profile: str = ...,
) -> ContextManager[MlflowHandle]: ...
