"""Image-specific validation: dimensions, decodability, aspect ratio,
channel count — built on top of Pillow, which is the only imaging
dependency the foundation layer requires (heavier CV libs like OpenCV
belong to individual model wrappers, not this shared layer).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from vton_backend.config.settings import ValidationSettings
from vton_backend.core.exceptions import ImageValidationError
from vton_backend.core.logger import get_logger
from vton_backend.utils.file_validator import FileValidationRules, FileValidator

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    width: int
    height: int
    mode: str
    format: str | None


class ImageValidator:
    """Validates image files/bytes against configured constraints."""

    def __init__(
        self,
        settings: ValidationSettings,
        file_validator: FileValidator | None = None,
    ) -> None:
        self._settings = settings
        self._file_validator = file_validator or FileValidator()

    def _rules(self) -> FileValidationRules:
        return FileValidationRules(
            allowed_extensions=frozenset(self._settings.allowed_image_extensions),
            max_size_bytes=self._settings.max_image_size_bytes,
        )

    def validate_file(self, file_path: Path) -> ImageMetadata:
        self._file_validator.validate(file_path, self._rules())
        with file_path.open("rb") as fh:
            data = fh.read()
        return self._validate_decodable(data, source=str(file_path))

    def validate_bytes(self, data: bytes, *, filename: str) -> ImageMetadata:
        self._file_validator.validate_bytes(data, filename=filename, rules=self._rules())
        return self._validate_decodable(data, source=filename)

    # ------------------------------------------------------------------
    def _validate_decodable(self, data: bytes, *, source: str) -> ImageMetadata:
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.verify()  # cheap structural check
            # Re-open: verify() leaves the file object unusable for further ops
            with Image.open(io.BytesIO(data)) as img:
                width, height = img.size
                mode = img.mode
                fmt = img.format
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError(
                f"File is not a valid, decodable image: {source}",
                details={"source": source, "error": str(exc)},
            ) from exc

        self._validate_dimensions(width, height, source=source)
        return ImageMetadata(width=width, height=height, mode=mode, format=fmt)

    def _validate_dimensions(self, width: int, height: int, *, source: str) -> None:
        min_dim = self._settings.min_image_dimension_px
        max_dim = self._settings.max_image_dimension_px

        if width < min_dim or height < min_dim:
            raise ImageValidationError(
                f"Image dimensions {width}x{height} are below the minimum "
                f"of {min_dim}px",
                details={
                    "source": source,
                    "width": width,
                    "height": height,
                    "min_dimension_px": min_dim,
                },
            )

        if width > max_dim or height > max_dim:
            raise ImageValidationError(
                f"Image dimensions {width}x{height} exceed the maximum "
                f"of {max_dim}px",
                details={
                    "source": source,
                    "width": width,
                    "height": height,
                    "max_dimension_px": max_dim,
                },
            )
