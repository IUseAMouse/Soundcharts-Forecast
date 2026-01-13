"""Utility modules for error handling and logging."""

from src.utils.errors import (
    SoundchartsForecastError,
    APIError,
    AuthenticationError,
    RateLimitError,
    DataError,
    StorageError,
    ForecastError,
    ValidationError,
)
from src.utils.logging import setup_logging, get_logger

__all__ = [
    # Errors
    "SoundchartsForecastError",
    "APIError",
    "AuthenticationError",
    "RateLimitError",
    "DataError",
    "StorageError",
    "ForecastError",
    "ValidationError",
    # Logging
    "setup_logging",
    "get_logger",
]