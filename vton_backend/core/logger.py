"""Centralized logging system built on top of `loguru`.

Design goals:
    * Single source of truth for logging configuration.
    * No global mutable state exposed to callers — configuration happens once
      via `configure_logging()`, and modules obtain a bound logger via
      `get_logger(__name__)`.
    * Structured, rotating file logs + human-readable console logs.
    * Safe to call `configure_logging()` multiple times (idempotent).
"""

from __future__ import annotations

import sys
from pathlib import Path
from threading import Lock
from typing import Optional

from loguru import logger as _loguru_logger

from vton_backend.core.constants import (
    DEFAULT_LOG_FORMAT,
    LOG_RETENTION_DAYS,
    LOG_ROTATION_SIZE,
    LogLevel,
)

__all__ = ["configure_logging", "get_logger"]

_configured: bool = False
_configure_lock: Lock = Lock()


def configure_logging(
    *,
    log_dir: Optional[Path] = None,
    console_level: LogLevel = LogLevel.INFO,
    file_level: LogLevel = LogLevel.DEBUG,
    enable_file_logging: bool = True,
    json_logs: bool = False,
) -> None:
    """Configure the global loguru sink set exactly once.

    Args:
        log_dir: Directory where rotating log files are written. Required if
            `enable_file_logging` is True.
        console_level: Minimum level emitted to stdout.
        file_level: Minimum level emitted to the log file.
        enable_file_logging: Whether to attach a rotating file sink.
        json_logs: Emit structured JSON logs instead of the formatted string
            (useful for log aggregation systems in production).
    """
    global _configured

    with _configure_lock:
        if _configured:
            return

        _loguru_logger.remove()  # drop loguru's default stderr sink

        _loguru_logger.add(
            sys.stdout,
            level=console_level.value,
            format=DEFAULT_LOG_FORMAT,
            colorize=True,
            backtrace=False,
            diagnose=False,
            enqueue=True,
        )

        if enable_file_logging:
            if log_dir is None:
                raise ValueError(
                    "log_dir must be provided when enable_file_logging=True"
                )
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file_path = log_dir / "vton_backend_{time:YYYY-MM-DD}.log"

            _loguru_logger.add(
                str(log_file_path),
                level=file_level.value,
                format=DEFAULT_LOG_FORMAT,
                rotation=LOG_ROTATION_SIZE,
                retention=LOG_RETENTION_DAYS,
                compression="zip",
                serialize=json_logs,
                backtrace=True,
                diagnose=False,
                enqueue=True,
            )

        _configured = True
        _loguru_logger.bind(module="core.logger").info(
            "Logging system configured (console_level={}, file_level={}, "
            "file_logging_enabled={})",
            console_level.value,
            file_level.value,
            enable_file_logging,
        )


def get_logger(name: str):
    """Return a logger bound with the caller's module name.

    If `configure_logging()` has not been called yet, this falls back to
    loguru's default stderr sink so imports never fail — but production
    entrypoints (API startup, CLI, workers) MUST call `configure_logging()`
    explicitly during bootstrap.
    """
    return _loguru_logger.bind(module=name)
