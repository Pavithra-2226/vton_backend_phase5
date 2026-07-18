"""Health, readiness, and diagnostics endpoints.

These endpoints deliberately avoid running any model inference — they
report on process/infrastructure health only, which is what orchestration
platforms (Kubernetes liveness/readiness probes, load balancers) need.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from vton_backend.api.dependencies import ApplicationContainer
from vton_backend.api.schemas import (
    DeviceInfoResponse,
    HealthResponse,
    ModelStatusResponse,
    ReadinessResponse,
)
from vton_backend.core.constants import PROJECT_NAME

router = APIRouter(tags=["health"])


def _get_container(request: Request) -> ApplicationContainer:
    return request.app.state.container


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    container = _get_container(request)
    return HealthResponse(
        status="ok",
        environment=container.settings.app.environment.value,
        version=PROJECT_NAME,
    )


@router.get("/health/device", response_model=DeviceInfoResponse)
def device_info(request: Request) -> DeviceInfoResponse:
    container = _get_container(request)
    detection = container.device_manager.detection()
    return DeviceInfoResponse(
        cuda_available=detection.cuda_available,
        mps_available=detection.mps_available,
        gpu_count=detection.gpu_count,
        detection_method=detection.detection_method,
    )


@router.get("/health/ready", response_model=ReadinessResponse)
def readiness(request: Request) -> ReadinessResponse:
    container = _get_container(request)
    registered_models = container.model_registry.registered_names()
    loaded_models = tuple(
        name
        for name in registered_models
        if container.model_manager.is_loaded(name)
    )
    return ReadinessResponse(
        ready=True,
        registered_models=registered_models,
        registered_wrappers=container.wrapper_registry.registered_names(),
        loaded_models=loaded_models,
    )


@router.get("/models", response_model=list[ModelStatusResponse])
def list_models(request: Request) -> list[ModelStatusResponse]:
    container = _get_container(request)
    statuses: list[ModelStatusResponse] = []
    for name, model_config in container.settings.models.items():
        statuses.append(
            ModelStatusResponse(
                name=name,
                enabled=model_config.enabled,
                registered=container.model_registry.is_registered(name),
                loaded=container.model_manager.is_loaded(name),
                checkpoint_available=container.checkpoint_manager.is_available(
                    model_config
                ),
            )
        )
    return statuses
