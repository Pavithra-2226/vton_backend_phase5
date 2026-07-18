"""Wrapper registry: mirrors `models.registry.ModelRegistry` but for
`BaseWrapper` factories, keyed by model name.

Kept as a distinct registry (rather than folding into `ModelRegistry`)
because wrappers and models have different construction lifecycles: a
wrapper is cheap to construct and typically instantiated per-request (or
per pipeline run), while models are expensive to load and typically
long-lived / cached by the orchestrator.
"""

from __future__ import annotations

from typing import Protocol

from vton_backend.core.exceptions import (
    WrapperAlreadyRegisteredError,
    WrapperNotRegisteredError,
)
from vton_backend.core.logger import get_logger
from vton_backend.models.base_model import BaseModel
from vton_backend.wrappers.base_wrapper import BaseWrapper

logger = get_logger(__name__)


class WrapperFactory(Protocol):
    def __call__(self, model: BaseModel) -> BaseWrapper:
        ...


class WrapperRegistry:
    """Maps model name -> factory callable that constructs its `BaseWrapper`."""

    def __init__(self) -> None:
        self._factories: dict[str, WrapperFactory] = {}

    def register(
        self, name: str, factory: WrapperFactory, *, overwrite: bool = False
    ) -> None:
        if name in self._factories and not overwrite:
            raise WrapperAlreadyRegisteredError(
                f"Wrapper for '{name}' is already registered",
                details={"model_name": name},
            )
        self._factories[name] = factory
        logger.debug("Registered wrapper factory: '{}'", name)

    def unregister(self, name: str) -> None:
        self._factories.pop(name, None)
        logger.debug("Unregistered wrapper factory: '{}'", name)

    def is_registered(self, name: str) -> bool:
        return name in self._factories

    def registered_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories.keys()))

    def create(self, name: str, model: BaseModel) -> BaseWrapper:
        factory = self._factories.get(name)
        if factory is None:
            raise WrapperNotRegisteredError(
                f"No wrapper factory registered for '{name}'. "
                f"Registered wrappers: {self.registered_names()}",
                details={"model_name": name, "registered": self.registered_names()},
            )
        return factory(model)
