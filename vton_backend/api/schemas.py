"""Pydantic request/response schemas for the API layer.

These are wire-format contracts only. They are mapped into internal
dataclasses (e.g. `RequestValidatorFields`) before touching business logic,
so the internal layers never depend on pydantic/FastAPI types.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    environment: str
    version: str


class DeviceInfoResponse(BaseModel):
    cuda_available: bool
    mps_available: bool
    gpu_count: int
    detection_method: str


class ReadinessResponse(BaseModel):
    ready: bool
    registered_models: tuple[str, ...]
    registered_wrappers: tuple[str, ...]
    loaded_models: tuple[str, ...]


class ModelStatusResponse(BaseModel):
    name: str
    enabled: bool
    registered: bool
    loaded: bool
    checkpoint_available: bool


class TryOnRequest(BaseModel):
    """Wire-format request for a virtual try-on job.

    NOTE: actual image bytes are expected via multipart file upload in the
    corresponding route, not embedded here — these fields describe
    accompanying metadata/options only.
    """

    person_image_filename: str = Field(..., min_length=1)
    garment_image_filename: str = Field(..., min_length=1)
    requested_stages: tuple[str, ...] = Field(default_factory=tuple)
    options: dict[str, Any] = Field(default_factory=dict)


class TryOnAcceptedResponse(BaseModel):
    request_id: str
    status: str
    stages: tuple[str, ...]
