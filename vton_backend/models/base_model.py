"""Abstract base class every AI model integration must implement.

`BaseModel` defines the lifecycle contract (load -> predict -> unload) and
wires in the shared infrastructure (device resolution, checkpoint
resolution, dependency checking) so concrete model classes only need to
implement the model-specific logic.

Concrete implementations (e.g. `InsightFaceModel`, `IDMVTONModel`) live in
per-model modules that are added LATER without modifying this file — this
is the Open/Closed Principle in action.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar

from vton_backend.config.settings import ModelConfig
from vton_backend.core.exceptions import ModelInferenceError, ModelNotLoadedError
from vton_backend.core.logger import get_logger
from vton_backend.utils.checkpoint_manager import CheckpointInfo, CheckpointManager
from vton_backend.utils.dependency_checker import DependencyChecker, DependencySpec
from vton_backend.utils.device_manager import DeviceManager, ResolvedDevice

logger = get_logger(__name__)

TInput = TypeVar("TInput")
TOutput = TypeVar("TOutput")


class ModelState(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    FAILED = "failed"


@dataclass(slots=True)
class ModelMetadata:
    """Descriptive, non-functional information about a model — used by the
    registry, API introspection endpoints, and logging.
    """

    name: str
    version: str
    task: str
    description: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


class BaseModel(ABC, Generic[TInput, TOutput]):
    """Lifecycle contract for every AI model in the pipeline.

    Generic over `TInput`/`TOutput` so concrete subclasses get static typing
    on `predict()` (e.g. `BaseModel[FaceAnalysisInput, FaceAnalysisOutput]`).

    Subclasses MUST implement:
        - `metadata` (property)
        - `required_dependencies` (property)
        - `_load_impl`
        - `_predict_impl`
        - `_unload_impl`

    The public `load`/`predict`/`unload` methods handle cross-cutting
    concerns (state tracking, error wrapping, logging) and delegate to the
    `_impl` methods for actual model-specific work.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        device_manager: DeviceManager,
        checkpoint_manager: CheckpointManager,
        dependency_checker: DependencyChecker | None = None,
    ) -> None:
        self._config = model_config
        self._device_manager = device_manager
        self._checkpoint_manager = checkpoint_manager
        self._dependency_checker = dependency_checker or DependencyChecker()

        self._state: ModelState = ModelState.UNLOADED
        self._resolved_device: ResolvedDevice | None = None
        self._checkpoint_info: CheckpointInfo | None = None

    # ------------------------------------------------------------------
    # Contract subclasses must fulfil
    # ------------------------------------------------------------------
    @property
    @abstractmethod
    def metadata(self) -> ModelMetadata:
        """Static descriptive metadata for this model."""
        raise NotImplementedError

    @property
    @abstractmethod
    def required_dependencies(self) -> list[DependencySpec]:
        """Third-party packages this model needs at runtime."""
        raise NotImplementedError

    @abstractmethod
    def _load_impl(
        self, checkpoint_info: CheckpointInfo, device: ResolvedDevice
    ) -> Any:
        """Load and return the underlying model object (e.g. a torch.nn.Module
        or onnxruntime.InferenceSession). Called at most once per `load()`.
        """
        raise NotImplementedError

    @abstractmethod
    def _predict_impl(self, model_handle: Any, inputs: TInput) -> TOutput:
        """Run inference. `model_handle` is whatever `_load_impl` returned."""
        raise NotImplementedError

    def _unload_impl(self, model_handle: Any) -> None:
        """Optional cleanup hook (free GPU memory, close sessions, etc.).
        Default is a no-op; override when needed.
        """
        return None

    # ------------------------------------------------------------------
    # Public lifecycle API
    # ------------------------------------------------------------------
    @property
    def state(self) -> ModelState:
        return self._state

    @property
    def is_loaded(self) -> bool:
        return self._state == ModelState.LOADED

    @property
    def config(self) -> ModelConfig:
        return self._config

    def load(self, *, auto_download: bool = True) -> None:
        """Resolve the checkpoint + device, verify dependencies, and load
        the underlying model. Idempotent: calling `load()` on an already
        loaded model is a no-op.
        """
        if self._state == ModelState.LOADED:
            logger.debug("Model '{}' already loaded; skipping.", self._config.name)
            return

        self._state = ModelState.LOADING
        logger.info("Loading model '{}'...", self._config.name)

        try:
            self._dependency_checker.check(self.required_dependencies)
            self._checkpoint_info = self._checkpoint_manager.resolve(
                self._config, auto_download=auto_download
            )
            self._resolved_device = self._device_manager.resolve(self._config.device)

            self._model_handle = self._load_impl(
                self._checkpoint_info, self._resolved_device
            )
            self._state = ModelState.LOADED
            logger.info(
                "Model '{}' loaded successfully on device '{}'.",
                self._config.name,
                self._resolved_device.device_string,
            )
        except Exception:
            self._state = ModelState.FAILED
            logger.exception("Failed to load model '{}'.", self._config.name)
            raise

    def predict(self, inputs: TInput) -> TOutput:
        """Run inference, raising `ModelNotLoadedError` if `load()` hasn't
        succeeded yet, and wrapping unexpected exceptions in
        `ModelInferenceError` for consistent error handling upstream.
        """
        if not self.is_loaded:
            raise ModelNotLoadedError(
                f"Model '{self._config.name}' must be loaded before predict()",
                details={"model_name": self._config.name, "state": self._state.value},
            )

        try:
            return self._predict_impl(self._model_handle, inputs)
        except Exception as exc:
            logger.exception("Inference failed for model '{}'.", self._config.name)
            raise ModelInferenceError(
                f"Inference failed for model '{self._config.name}': {exc}",
                details={"model_name": self._config.name},
            ) from exc

    def unload(self) -> None:
        if self._state != ModelState.LOADED:
            return
        try:
            self._unload_impl(self._model_handle)
        finally:
            self._model_handle = None
            self._state = ModelState.UNLOADED
            logger.info("Model '{}' unloaded.", self._config.name)

    def __enter__(self) -> "BaseModel[TInput, TOutput]":
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.unload()
