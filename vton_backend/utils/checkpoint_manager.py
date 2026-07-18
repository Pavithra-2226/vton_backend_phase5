"""Checkpoint lifecycle management: resolves where a model's weights should
live on disk, ensures they are present (downloading if necessary and
configured), and verifies integrity.

This is the single component `BaseModel` implementations call into to
obtain a ready-to-load checkpoint path — they never touch the filesystem or
network directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vton_backend.config.settings import ModelConfig
from vton_backend.core.constants import ALLOWED_CHECKPOINT_EXTENSIONS
from vton_backend.core.exceptions import (
    CheckpointIntegrityError,
    CheckpointNotFoundError,
)
from vton_backend.core.logger import get_logger
from vton_backend.utils.download_manager import DownloadManager
from vton_backend.utils.path_manager import PathManager

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class CheckpointInfo:
    model_name: str
    path: Path
    size_bytes: int
    sha256: str | None


class CheckpointManager:
    """Resolves and materializes model checkpoints on local disk."""

    def __init__(
        self,
        path_manager: PathManager,
        download_manager: DownloadManager,
    ) -> None:
        self._path_manager = path_manager
        self._download_manager = download_manager

    def resolve(
        self,
        model_config: ModelConfig,
        *,
        auto_download: bool = True,
        show_progress_bar: bool = True,
    ) -> CheckpointInfo:
        """Ensure a checkpoint exists locally, downloading it if necessary
        and permitted, then return its resolved location and metadata.

        Raises:
            CheckpointNotFoundError: if the checkpoint is missing and either
                `auto_download` is False or no `checkpoint_url` is
                configured.
            CheckpointIntegrityError: if the checkpoint extension is not a
                recognized model weight format.
        """
        if not model_config.checkpoint_filename:
            raise CheckpointNotFoundError(
                f"No checkpoint_filename configured for model '{model_config.name}'",
                details={"model_name": model_config.name},
            )

        checkpoint_path = self._path_manager.checkpoint_path_for(
                model_config.checkpoint_filename,
                subdir=model_config.checkpoint_subdir,
        )

        print("FINAL PATH :", checkpoint_path)
        
        self._validate_extension(checkpoint_path, model_config.name)

        if not checkpoint_path.exists():
            if not auto_download or not model_config.checkpoint_url:
                raise CheckpointNotFoundError(
                    f"Checkpoint for '{model_config.name}' not found at "
                    f"{checkpoint_path} and auto-download is unavailable",
                    details={
                        "model_name": model_config.name,
                        "path": str(checkpoint_path),
                        "auto_download": auto_download,
                        "has_url": bool(model_config.checkpoint_url),
                    },
                )
            self._download_manager.download(
                model_config.checkpoint_url,
                checkpoint_path,
                expected_sha256=model_config.checkpoint_sha256 or None,
                show_progress_bar=show_progress_bar,
            )
        elif model_config.checkpoint_sha256:
            self._verify_integrity(checkpoint_path, model_config)

        return CheckpointInfo(
            model_name=model_config.name,
            path=checkpoint_path,
            size_bytes=checkpoint_path.stat().st_size,
            sha256=model_config.checkpoint_sha256 or None,
        )

    def is_available(self, model_config: ModelConfig) -> bool:
        if not model_config.checkpoint_filename:
            return False
        path = self._path_manager.checkpoint_path_for(
            model_config.checkpoint_filename,
            subdir=model_config.checkpoint_subdir,
        )
        return path.exists() and path.stat().st_size > 0
    # ------------------------------------------------------------------
    def _validate_extension(self, path: Path, model_name: str) -> None:
        if path.suffix.lower() not in ALLOWED_CHECKPOINT_EXTENSIONS:
            raise CheckpointIntegrityError(
                f"Checkpoint extension '{path.suffix}' for model "
                f"'{model_name}' is not a recognized weight format",
                details={
                    "model_name": model_name,
                    "extension": path.suffix,
                    "allowed_extensions": sorted(ALLOWED_CHECKPOINT_EXTENSIONS),
                },
            )

    def _verify_integrity(self, path: Path, model_config: ModelConfig) -> None:
        actual_hash = DownloadManager._compute_sha256(path)  # noqa: SLF001
        if actual_hash != model_config.checkpoint_sha256:
            raise CheckpointIntegrityError(
                f"Checksum mismatch for existing checkpoint of "
                f"'{model_config.name}'",
                details={
                    "model_name": model_config.name,
                    "path": str(path),
                    "expected_sha256": model_config.checkpoint_sha256,
                    "actual_sha256": actual_hash,
                },
            )
