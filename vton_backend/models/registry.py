"""Model registry: a central catalogue mapping model names to the factory
functions/classes that construct them.

This is the mechanism that lets new models (InsightFace, DWPose, ...) be
plugged into the system WITHOUT modifying orchestrator, API, or service
code. Each model module registers itself; the orchestrator only ever asks
the registry for "the model named X" — it has zero knowledge of concrete
model classes.

No global mutable state: the registry is an explicit object, constructed
once during application bootstrap and passed via dependency injection (or
accessed through the composition root). See `api/dependencies.py` for the
process-wide instance used by the running service.
"""

from __future__ import annotations

from typing import Callable, Protocol

from vton_backend.config.settings import ModelConfig
from vton_backend.core.exceptions import (
    ModelAlreadyRegisteredError,
    ModelNotRegisteredError,
)
from vton_backend.core.logger import get_logger
from vton_backend.models.base_model import BaseModel
from vton_backend.utils.checkpoint_manager import CheckpointManager
from vton_backend.utils.dependency_checker import DependencyChecker
from vton_backend.utils.device_manager import DeviceManager

logger = get_logger(__name__)


class ModelFactory(Protocol):
    """Callable signature every registered model factory must satisfy."""

    def __call__(
        self,
        model_config: ModelConfig,
        device_manager: DeviceManager,
        checkpoint_manager: CheckpointManager,
        dependency_checker: DependencyChecker | None = None,
    ) -> BaseModel:
        ...


class ModelRegistry:
    """Maps model name -> factory callable that constructs a `BaseModel`.

    Usage (typically inside each model's own module, at import time or via
    an explicit `register_all_models()` bootstrap function):

        registry.register("insightface", InsightFaceModel)

    Then, anywhere in the app:

        model = registry.create(
            "insightface", model_config, device_manager, checkpoint_manager
        )
    """

    def __init__(self) -> None:
        self._factories: dict[str, ModelFactory] = {}

    def register(
        self, name: str, factory: ModelFactory, *, overwrite: bool = False
    ) -> None:
        if name in self._factories and not overwrite:
            raise ModelAlreadyRegisteredError(
                f"Model '{name}' is already registered",
                details={"model_name": name},
            )
        self._factories[name] = factory
        logger.debug("Registered model factory: '{}'", name)

    def unregister(self, name: str) -> None:
        self._factories.pop(name, None)
        logger.debug("Unregistered model factory: '{}'", name)

    def is_registered(self, name: str) -> bool:
        return name in self._factories

    def registered_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories.keys()))

    def create(
        self,
        name: str,
        model_config: ModelConfig,
        device_manager: DeviceManager,
        checkpoint_manager: CheckpointManager,
        dependency_checker: DependencyChecker | None = None,
    ) -> BaseModel:
        factory = self._factories.get(name)
        if factory is None:
            raise ModelNotRegisteredError(
                f"No model factory registered for '{name}'. "
                f"Registered models: {self.registered_names()}",
                details={"model_name": name, "registered": self.registered_names()},
            )
        return factory(
            model_config=model_config,
            device_manager=device_manager,
            checkpoint_manager=checkpoint_manager,
            dependency_checker=dependency_checker,
        )
