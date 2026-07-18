"""Robust checkpoint/asset download manager with retries, streaming, and
checksum verification. Used by `CheckpointManager` and, indirectly, any
model wrapper that needs to fetch weights on first run.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import requests
from tqdm import tqdm

from vton_backend.config.settings import DownloadSettings
from vton_backend.core.exceptions import DownloadError, DownloadRetryExhaustedError
from vton_backend.core.logger import get_logger

logger = get_logger(__name__)

ProgressCallback = Callable[[int, int], None]  # (bytes_downloaded, total_bytes)


@dataclass(frozen=True, slots=True)
class DownloadResult:
    destination: Path
    bytes_downloaded: int
    sha256: str


class DownloadManager:
    """Downloads files over HTTP(S) with retry/backoff and streaming writes,
    so multi-gigabyte model checkpoints never need to fit in memory.
    """

    def __init__(self, settings: DownloadSettings) -> None:
        self._settings = settings

    def download(
        self,
        url: str,
        destination: Path,
        *,
        expected_sha256: Optional[str] = None,
        progress_callback: Optional[ProgressCallback] = None,
        show_progress_bar: bool = True,
    ) -> DownloadResult:
        """Download `url` to `destination`, retrying on transient failures.

        Skips the download entirely (idempotent) if `destination` already
        exists and matches `expected_sha256` (when provided).
        """
        if destination.exists() and expected_sha256:
            existing_hash = self._compute_sha256(destination)
            if existing_hash == expected_sha256:
                logger.info(
                    "Checkpoint already present and checksum verified: {}",
                    destination,
                )
                return DownloadResult(
                    destination=destination,
                    bytes_downloaded=destination.stat().st_size,
                    sha256=existing_hash,
                )
            logger.warning(
                "Existing file at {} failed checksum verification; re-downloading.",
                destination,
            )

        destination.parent.mkdir(parents=True, exist_ok=True)

        last_exception: Exception | None = None
        for attempt in range(1, self._settings.max_retries + 1):
            try:
                return self._download_once(
                    url,
                    destination,
                    expected_sha256=expected_sha256,
                    progress_callback=progress_callback,
                    show_progress_bar=show_progress_bar,
                )
            except (requests.RequestException, DownloadError, OSError) as exc:
                last_exception = exc
                logger.warning(
                    "Download attempt {}/{} failed for {}: {}",
                    attempt,
                    self._settings.max_retries,
                    url,
                    exc,
                )
                if attempt < self._settings.max_retries:
                    backoff = self._settings.retry_backoff_seconds * attempt
                    time.sleep(backoff)

        raise DownloadRetryExhaustedError(
            f"Failed to download {url} after {self._settings.max_retries} attempts",
            details={"url": url, "last_error": str(last_exception)},
        )

    # ------------------------------------------------------------------
    def _download_once(
        self,
        url: str,
        destination: Path,
        *,
        expected_sha256: Optional[str],
        progress_callback: Optional[ProgressCallback],
        show_progress_bar: bool,
    ) -> DownloadResult:
        tmp_destination = destination.with_suffix(destination.suffix + ".part")

        with requests.get(url, stream=True, timeout=30) as response:
            response.raise_for_status()
            total_size = int(response.headers.get("Content-Length", 0))
            hasher = hashlib.sha256()
            downloaded = 0

            progress_bar = (
                tqdm(
                    total=total_size or None,
                    unit="B",
                    unit_scale=True,
                    desc=destination.name,
                )
                if show_progress_bar
                else None
            )

            try:
                with tmp_destination.open("wb") as fh:
                    for chunk in response.iter_content(
                        chunk_size=self._settings.chunk_size_bytes
                    ):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        hasher.update(chunk)
                        downloaded += len(chunk)
                        if progress_bar:
                            progress_bar.update(len(chunk))
                        if progress_callback:
                            progress_callback(downloaded, total_size)
            finally:
                if progress_bar:
                    progress_bar.close()

        digest = hasher.hexdigest()
        if (
            self._settings.verify_checksum
            and expected_sha256
            and digest != expected_sha256
        ):
            tmp_destination.unlink(missing_ok=True)
            raise DownloadError(
                f"Checksum mismatch for {url}: expected {expected_sha256}, got {digest}",
                details={
                    "url": url,
                    "expected_sha256": expected_sha256,
                    "actual_sha256": digest,
                },
            )

        tmp_destination.replace(destination)
        logger.info("Downloaded {} -> {} ({} bytes)", url, destination, downloaded)
        return DownloadResult(
            destination=destination, bytes_downloaded=downloaded, sha256=digest
        )

    @staticmethod
    def _compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(chunk_size), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
