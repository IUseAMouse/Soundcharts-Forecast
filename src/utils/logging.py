"""Logging configuration for the application."""

import logging
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Literal


# Log format
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Colors for console output
COLORS = {
    "DEBUG": "\033[36m",     # Cyan
    "INFO": "\033[32m",      # Green
    "WARNING": "\033[33m",   # Yellow
    "ERROR": "\033[31m",     # Red
    "CRITICAL": "\033[35m",  # Magenta
    "RESET": "\033[0m",      # Reset
}


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors for console output."""

    def format(self, record: logging.LogRecord) -> str:
        # Add color based on level
        levelname = record.levelname
        if levelname in COLORS:
            record.levelname = f"{COLORS[levelname]}{levelname}{COLORS['RESET']}"
        
        return super().format(record)


def setup_logging(
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO",
    log_file: bool = False,
    log_dir: Path | None = None,
) -> None:
    """
    Configure logging for the application.

    Args:
        level: Logging level
        log_file: Whether to also log to a file
        log_dir: Directory for log files (default: ./logs)
    """
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Console handler with colors
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level))
    console_handler.setFormatter(ColoredFormatter(LOG_FORMAT, LOG_DATE_FORMAT))
    root_logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        if log_dir is None:
            log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)

        log_filename = f"soundcharts_forecast_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_dir / log_filename, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)  # Always log everything to file
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT))
        root_logger.addHandler(file_handler)

    # Set levels for noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
    logging.getLogger("lightning").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the given name.

    Args:
        name: Logger name (usually __name__)

    Returns:
        Configured logger
    """
    return logging.getLogger(name)


class LogContext:
    """Context manager for logging operations with timing."""

    def __init__(self, logger: logging.Logger, operation: str, level: int = logging.INFO):
        self.logger = logger
        self.operation = operation
        self.level = level
        self.start_time: datetime | None = None

    def __enter__(self) -> "LogContext":
        self.start_time = datetime.now()
        self.logger.log(self.level, f"Starting: {self.operation}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        duration = (datetime.now() - self.start_time).total_seconds()

        if exc_type is not None:
            # Log full traceback
            self.logger.error(
                f"Failed: {self.operation} after {duration:.2f}s\n"
                f"{''.join(traceback.format_exception(exc_type, exc_val, exc_tb))}"
            )
            return False

        self.logger.log(self.level, f"Completed: {self.operation} in {duration:.2f}s")
        return False


def log_exception(logger: logging.Logger, message: str, exc: Exception) -> None:
    """
    Log an exception with full traceback.
    
    Args:
        logger: The logger to use
        message: Context message
        exc: The exception to log
    """
    logger.error(
        f"{message}\n"
        f"Exception: {type(exc).__name__}: {exc}\n"
        f"Traceback:\n{''.join(traceback.format_tb(exc.__traceback__))}"
    )


def log_function_call(logger: logging.Logger):
    """Decorator to log function calls with arguments and return values."""

    def decorator(func):
        def wrapper(*args, **kwargs):
            func_name = func.__name__
            logger.debug(f"Calling {func_name} with args={args}, kwargs={kwargs}")
            
            try:
                result = func(*args, **kwargs)
                logger.debug(f"{func_name} returned successfully")
                return result
            except Exception as e:
                logger.error(
                    f"{func_name} raised {type(e).__name__}: {e}\n"
                    f"Traceback:\n{''.join(traceback.format_tb(e.__traceback__))}"
                )
                raise

        return wrapper
    return decorator