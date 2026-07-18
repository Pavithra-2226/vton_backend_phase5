"""Generic, format-agnostic file validation (existence, size, extension,
MIME type). Image-specific validation lives in `image_validator.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from vton_backend.core.exceptions import FileValidationError
from vton_backend.core.logger import get_logger

logger = get_logger(__name__)

try:
    import magic as _python_magic  # type: ignore

    _HAS_MAGIC = True
except ImportError:  # pragma: no cover - environment-dependent
    _HAS_MAGIC = False


@dataclass(frozen=True, slots=True)
class FileValidationRules:
    allowed_extensions: frozenset[str]
    max_size_bytes: int
    allowed_mime_types: frozenset[str] | None = None


class FileValidator:
    """Stateless validator applying a `FileValidationRules` policy to files."""

    def validate(self, file_path: Path, rules: FileValidationRules) -> None:
        self._validate_exists(file_path)
        self._validate_extension(file_path, rules.allowed_extensions)
        self._validate_size(file_path, rules.max_size_bytes)
        if rules.allowed_mime_types:
            self._validate_mime_type(file_path, rules.allowed_mime_types)

    def validate_bytes(
        self,
        data: bytes,
        *,
        filename: str,
        rules: FileValidationRules,
    ) -> None:
        """Validate an in-memory byte payload (e.g. an uploaded file) without
        requiring it to already exist on disk.
        """
        extension = Path(filename).suffix.lower()
        if extension not in rules.allowed_extensions:
            raise FileValidationError(
                f"File extension '{extension}' is not allowed",
                details={
                    "filename": filename,
                    "allowed_extensions": sorted(rules.allowed_extensions),
                },
            )

        if len(data) == 0:
            raise FileValidationError(
                "Uploaded file is empty", details={"filename": filename}
            )

        if len(data) > rules.max_size_bytes:
            raise FileValidationError(
                f"File size {len(data)} bytes exceeds maximum of "
                f"{rules.max_size_bytes} bytes",
                details={
                    "filename": filename,
                    "size_bytes": len(data),
                    "max_size_bytes": rules.max_size_bytes,
                },
            )

        if rules.allowed_mime_types and _HAS_MAGIC:
            detected_mime = _python_magic.from_buffer(data, mime=True)
            if detected_mime not in rules.allowed_mime_types:
                raise FileValidationError(
                    f"Detected MIME type '{detected_mime}' is not allowed",
                    details={
                        "filename": filename,
                        "detected_mime_type": detected_mime,
                        "allowed_mime_types": sorted(rules.allowed_mime_types),
                    },
                )

    # ------------------------------------------------------------------
    def _validate_exists(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            raise FileValidationError(
                f"File does not exist: {file_path}",
                details={"path": str(file_path)},
            )

    def _validate_extension(
        self, file_path: Path, allowed_extensions: frozenset[str]
    ) -> None:
        extension = file_path.suffix.lower()
        if extension not in allowed_extensions:
            raise FileValidationError(
                f"File extension '{extension}' is not allowed",
                details={
                    "path": str(file_path),
                    "allowed_extensions": sorted(allowed_extensions),
                },
            )

    def _validate_size(self, file_path: Path, max_size_bytes: int) -> None:
        size = file_path.stat().st_size
        if size == 0:
            raise FileValidationError(
                f"File is empty: {file_path}", details={"path": str(file_path)}
            )
        if size > max_size_bytes:
            raise FileValidationError(
                f"File size {size} bytes exceeds maximum of {max_size_bytes} bytes",
                details={
                    "path": str(file_path),
                    "size_bytes": size,
                    "max_size_bytes": max_size_bytes,
                },
            )

    def _validate_mime_type(
        self, file_path: Path, allowed_mime_types: frozenset[str]
    ) -> None:
        if not _HAS_MAGIC:
            logger.warning(
                "python-magic not installed; skipping MIME type validation for {}",
                file_path,
            )
            return
        detected_mime = _python_magic.from_file(str(file_path), mime=True)
        if detected_mime not in allowed_mime_types:
            raise FileValidationError(
                f"Detected MIME type '{detected_mime}' is not allowed",
                details={
                    "path": str(file_path),
                    "detected_mime_type": detected_mime,
                    "allowed_mime_types": sorted(allowed_mime_types),
                },
            )
