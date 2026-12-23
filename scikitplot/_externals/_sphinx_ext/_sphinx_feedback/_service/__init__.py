"""Server-only generic page-feedback service API."""

from ._config import (
    PLACE_ENVS,
    FeedbackServiceConfig,
    FeedbackServiceConfigError,
    StorageTarget,
    load_service_config,
    parse_storage_targets,
)
from ._core import FeedbackServiceUnavailable, PageFeedbackService

__all__ = [
    "PLACE_ENVS",
    "FeedbackServiceConfig",
    "FeedbackServiceConfigError",
    "FeedbackServiceUnavailable",
    "PageFeedbackService",
    "StorageTarget",
    "load_service_config",
    "parse_storage_targets",
]
