"""Small, dependency-free utility functions shared across the codebase.

Anything here must be pure (no I/O, no global state) so it stays trivially
testable and safe to import from any layer.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from vton_backend.core.logger import get_logger

logger = get_logger(__name__)


def generate_request_id() -> str:
    """Generate a URL-safe unique identifier for tracing a single request
    through logs across the whole pipeline.
    """
    return uuid.uuid4().hex


def human_readable_bytes(num_bytes: int) -> str:
    """Format a byte count as a human-readable string (e.g. '512.3 MB')."""
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} PB"


def deep_merge_dicts(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `overlay` into `base`, returning a new dict.
    Non-dict values in `overlay` fully replace the corresponding `base` value.
    """
    merged = dict(base)
    for key, value in overlay.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def chunked(sequence: list[Any], size: int) -> Iterator[list[Any]]:
    """Yield successive `size`-length chunks from `sequence`."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    for i in range(0, len(sequence), size):
        yield sequence[i : i + size]


def truncate_string(value: str, max_length: int = 200, *, suffix: str = "...") -> str:
    if len(value) <= max_length:
        return value
    return value[: max_length - len(suffix)] + suffix


@contextmanager
def timed_operation(operation_name: str) -> Iterator[None]:
    """Context manager that logs the wall-clock duration of a block.

    Usage:
        with timed_operation("insightface.inference"):
            run_model()
    """
    start = time.perf_counter()
    logger.debug("Starting operation: {}", operation_name)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info("Operation '{}' completed in {:.3f}s", operation_name, elapsed)


def safe_get(d: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Retrieve a nested value from a dict using dot notation, e.g.
    `safe_get(cfg, "models.insightface.enabled")`.
    """
    cursor: Any = d
    for part in dotted_key.split("."):
        if not isinstance(cursor, dict) or part not in cursor:
            return default
        cursor = cursor[part]
    return cursor


class Timer:
    """Explicit start/stop timer for cases where a context manager isn't
    convenient (e.g. straddling multiple pipeline stage boundaries).
    """

    __slots__ = ("_start", "_elapsed")

    def __init__(self) -> None:
        self._start: float | None = None
        self._elapsed: float = 0.0

    def start(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def stop(self) -> float:
        if self._start is None:
            raise RuntimeError("Timer.stop() called before Timer.start()")
        self._elapsed = time.perf_counter() - self._start
        self._start = None
        return self._elapsed

    @property
    def elapsed_seconds(self) -> float:
        return self._elapsed
