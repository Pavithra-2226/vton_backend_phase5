"""Centralized exception hierarchy for the Virtual Try-On backend.

All custom exceptions inherit from `VTONBaseException`, giving callers (e.g.
the FastAPI exception handlers) a single type to catch while still allowing
fine-grained handling of specific failure modes.
"""

from __future__ import annotations

from typing import Any, Optional


class VTONBaseException(Exception):
    """Base class for every exception raised by this codebase.

    Attributes:
        message: Human-readable error message.
        error_code: Stable, machine-readable identifier (e.g. for API
            responses / client-side error handling).
        details: Optional structured context (field names, values, etc.).
    """

    error_code: str = "VTON_ERROR"
    http_status: int = 500

    def __init__(
        self,
        message: str,
        *,
        error_code: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.message = message
        self.error_code = error_code or self.__class__.error_code
        self.details = details or {}
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "details": self.details,
        }

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{self.__class__.__name__}(message={self.message!r}, error_code={self.error_code!r})"


# --------------------------------------------------------------------------
# Configuration errors
# --------------------------------------------------------------------------
class ConfigurationError(VTONBaseException):
    error_code = "CONFIGURATION_ERROR"
    http_status = 500


class ConfigFileNotFoundError(ConfigurationError):
    error_code = "CONFIG_FILE_NOT_FOUND"
    http_status = 500


class ConfigValidationError(ConfigurationError):
    error_code = "CONFIG_VALIDATION_ERROR"
    http_status = 500


# --------------------------------------------------------------------------
# Device / hardware errors
# --------------------------------------------------------------------------
class DeviceError(VTONBaseException):
    error_code = "DEVICE_ERROR"
    http_status = 500


class NoGPUAvailableError(DeviceError):
    error_code = "NO_GPU_AVAILABLE"
    http_status = 503


class InsufficientVRAMError(DeviceError):
    error_code = "INSUFFICIENT_VRAM"
    http_status = 503


# --------------------------------------------------------------------------
# Path / filesystem errors
# --------------------------------------------------------------------------
class PathError(VTONBaseException):
    error_code = "PATH_ERROR"
    http_status = 500


class PathNotFoundError(PathError):
    error_code = "PATH_NOT_FOUND"
    http_status = 404


class PathPermissionError(PathError):
    error_code = "PATH_PERMISSION_DENIED"
    http_status = 403


# --------------------------------------------------------------------------
# Validation errors
# --------------------------------------------------------------------------
class ValidationError(VTONBaseException):
    error_code = "VALIDATION_ERROR"
    http_status = 422


class FileValidationError(ValidationError):
    error_code = "FILE_VALIDATION_ERROR"
    http_status = 422


class ImageValidationError(ValidationError):
    error_code = "IMAGE_VALIDATION_ERROR"
    http_status = 422


class RequestValidationError(ValidationError):
    error_code = "REQUEST_VALIDATION_ERROR"
    http_status = 422


class GarmentValidationError(ValidationError):
    """Raised when a garment image fails segmentation/quality validation
    (e.g. empty or implausible foreground mask, resolution too low) during
    `garment_processor.GarmentProcessor.process()`.
    """

    error_code = "GARMENT_VALIDATION_ERROR"
    http_status = 422


# --------------------------------------------------------------------------
# Dependency errors
# --------------------------------------------------------------------------
class DependencyError(VTONBaseException):
    error_code = "DEPENDENCY_ERROR"
    http_status = 500


class MissingDependencyError(DependencyError):
    error_code = "MISSING_DEPENDENCY"
    http_status = 500


class DependencyVersionMismatchError(DependencyError):
    error_code = "DEPENDENCY_VERSION_MISMATCH"
    http_status = 500


# --------------------------------------------------------------------------
# Checkpoint / download errors
# --------------------------------------------------------------------------
class CheckpointError(VTONBaseException):
    error_code = "CHECKPOINT_ERROR"
    http_status = 500


class CheckpointNotFoundError(CheckpointError):
    error_code = "CHECKPOINT_NOT_FOUND"
    http_status = 404


class CheckpointIntegrityError(CheckpointError):
    error_code = "CHECKPOINT_INTEGRITY_ERROR"
    http_status = 500


class DownloadError(VTONBaseException):
    error_code = "DOWNLOAD_ERROR"
    http_status = 502


class DownloadRetryExhaustedError(DownloadError):
    error_code = "DOWNLOAD_RETRY_EXHAUSTED"
    http_status = 502


# --------------------------------------------------------------------------
# Model / wrapper / registry errors
# --------------------------------------------------------------------------
class ModelError(VTONBaseException):
    error_code = "MODEL_ERROR"
    http_status = 500


class ModelNotLoadedError(ModelError):
    error_code = "MODEL_NOT_LOADED"
    http_status = 503


class ModelLoadError(ModelError):
    error_code = "MODEL_LOAD_ERROR"
    http_status = 500


class ModelInferenceError(ModelError):
    error_code = "MODEL_INFERENCE_ERROR"
    http_status = 500


class ModelAlreadyRegisteredError(ModelError):
    error_code = "MODEL_ALREADY_REGISTERED"
    http_status = 500


class ModelNotRegisteredError(ModelError):
    error_code = "MODEL_NOT_REGISTERED"
    http_status = 500


class WrapperError(VTONBaseException):
    error_code = "WRAPPER_ERROR"
    http_status = 500


class WrapperNotRegisteredError(WrapperError):
    error_code = "WRAPPER_NOT_REGISTERED"
    http_status = 500


class WrapperAlreadyRegisteredError(WrapperError):
    error_code = "WRAPPER_ALREADY_REGISTERED"
    http_status = 500


# --------------------------------------------------------------------------
# Orchestration / pipeline errors
# --------------------------------------------------------------------------
class PipelineError(VTONBaseException):
    error_code = "PIPELINE_ERROR"
    http_status = 500


class PipelineStageError(PipelineError):
    error_code = "PIPELINE_STAGE_ERROR"
    http_status = 500


class PipelineConfigurationError(PipelineError):
    error_code = "PIPELINE_CONFIGURATION_ERROR"
    http_status = 500
