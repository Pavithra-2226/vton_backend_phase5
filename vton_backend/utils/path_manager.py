"""Centralized, safe filesystem path resolution.

No component in this codebase should hardcode or manually concatenate
paths — everything goes through `PathManager`, which is constructed once
from `PathSettings` and passed around explicitly (dependency injection,
no globals).
"""

from __future__ import annotations

from pathlib import Path

from vton_backend.config.settings import PathSettings
from vton_backend.core.exceptions import PathNotFoundError, PathPermissionError
from vton_backend.core.logger import get_logger

logger = get_logger(__name__)


class PathManager:
    """Resolves, creates, and validates all application directories/files."""

    def __init__(self, settings: PathSettings) -> None:
        self._settings = settings

    # ------------------------------------------------------------------
    # Directory accessors
    # ------------------------------------------------------------------
    @property
    def base_dir(self) -> Path:
        return self._settings.base_dir

    @property
    def data_dir(self) -> Path:
        return self._settings.data_path

    @property
    def checkpoints_dir(self) -> Path:
        return self._settings.checkpoints_path

    @property
    def logs_dir(self) -> Path:
        return self._settings.logs_path

    @property
    def temp_dir(self) -> Path:
        return self._settings.temp_path

    @property
    def outputs_dir(self) -> Path:
        return self._settings.outputs_path

    @property
    def cache_dir(self) -> Path:
        return self._settings.cache_path

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def ensure_directories(self) -> None:
        """Create every managed directory if it doesn't exist yet."""
        for path in self._settings.all_paths():
            path.mkdir(parents=True, exist_ok=True)
            logger.debug("Ensured directory exists: {}", path)

    # ------------------------------------------------------------------
    # Model-specific helpers
    # ------------------------------------------------------------------
    def checkpoint_path_for(self, filename: str, subdir: str | None = None) -> Path:
        """Return the resolved path for a model checkpoint file, optionally
        nested under a per-model subdirectory (checkpoints/<subdir>/<filename>).
        """
        base = self.checkpoints_dir / subdir if subdir else self.checkpoints_dir
        return base / filename

    def output_path_for(self, filename: str, subdir: str | None = None) -> Path:
        base = self.outputs_dir if subdir is None else self.outputs_dir / subdir
        base.mkdir(parents=True, exist_ok=True)
        return base / filename

    def temp_path_for(self, filename: str) -> Path:
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        return self.temp_dir / filename

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    def require_exists(self, path: Path) -> Path:
        if not path.exists():
            raise PathNotFoundError(
                f"Required path does not exist: {path}", details={"path": str(path)}
            )
        return path

    def require_writable(self, path: Path) -> Path:
        target_dir = path if path.is_dir() else path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        probe = target_dir / ".vton_write_probe"
        try:
            probe.touch(exist_ok=True)
            probe.unlink(missing_ok=True)
        except OSError as exc:
            raise PathPermissionError(
                f"Directory is not writable: {target_dir}",
                details={"path": str(target_dir), "error": str(exc)},
            ) from exc
        return path

    def is_within_base_dir(self, path: Path) -> bool:
        """Guards against path traversal outside the managed project tree."""
        try:
            resolved = path.resolve()
            resolved.relative_to(self.base_dir.resolve())
            return True
        except ValueError:
            return False
