"""Lazily loads and caches `BaseModel` instances for the orchestrator.

Model loading (reading multi-GB checkpoints onto a GPU) is expensive, so
models are loaded once and reused across requests for the lifetime of the
process, rather than per-request. This manager is the single place that
owns that cache — the orchestrator itself stays stateless with respect to
model instances.

THIS FILE MERGES TWO PREVIOUSLY SEPARATE `model_manager.py` FILES:

    1. The vton_backend-phase `ModelManager` — generic, registry-driven:
       `get(model_name)` looks up a model's config, asks `ModelRegistry`
       to construct it, loads it, and caches it. This is what
       `PipelineOrchestrator` calls and its API (`model_manager.get(name)`)
       is UNCHANGED below.

    2. The core.loaders-phase `ModelManager` — named convenience getters
       (`get_birefnet()`, `get_schp()`, etc.) for the 8 loader-backed
       models (BiRefNet, DensePose, DWPose, SCHP, SAM2, InsightFace,
       InstantID, IDM-VTON).

    Rather than keeping two files with two different lazy-loading caches
    (which would risk loading the same model twice under two different
    code paths), the named getters below are now thin wrappers around the
    SAME `get(name)` / `self._instances` cache used by the orchestrator.
    Calling `get_birefnet()` and `get("birefnet")` return the exact same
    cached instance — there is only ever one loading path, one cache.

    The 8 loader-backed model names are registered as ordinary `BaseModel`
    factories in `ModelRegistry` (see
    `vton_backend/models/loader_backed_model.py`, the `BaseModel` adapter
    around `core.loaders.BaseLoader`, and
    `vton_backend/models/loader_registrations.py`, which registers them).
    From `get()`'s point of view a loader-backed model is indistinguishable
    from any hand-written one.
"""

from __future__ import annotations

from threading import Lock

from vton_backend.config.settings import Settings
from vton_backend.core.exceptions import ModelNotRegisteredError
from vton_backend.core.logger import get_logger
from vton_backend.models.base_model import BaseModel
from vton_backend.models.registry import ModelRegistry
from vton_backend.utils.checkpoint_manager import CheckpointManager
from vton_backend.utils.dependency_checker import DependencyChecker
from vton_backend.utils.device_manager import DeviceManager

logger = get_logger(__name__)

_BIREFNET = "birefnet"
_DENSEPOSE = "densepose"
_DWPOSE = "dwpose"
_SCHP = "schp_human_parsing"
_SAM2 = "sam2"
_INSIGHTFACE = "insightface"
_INSTANTID = "instantid"
_IDM_VTON = "idm_vton"


class ModelManager:
    """Thread-safe lazy-loading cache of `BaseModel` instances, keyed by
    model name.
    """

    def __init__(
        self,
        settings: Settings,
        model_registry: ModelRegistry,
        device_manager: DeviceManager,
        checkpoint_manager: CheckpointManager,
        dependency_checker: DependencyChecker | None = None,
    ) -> None:
        self._settings = settings
        self._model_registry = model_registry
        self._device_manager = device_manager
        self._checkpoint_manager = checkpoint_manager
        self._dependency_checker = dependency_checker or DependencyChecker()

        self._instances: dict[str, BaseModel] = {}
        self._lock = Lock()

    def get(self, model_name: str, *, auto_download: bool = True) -> BaseModel:
        """Return a loaded `BaseModel` for `model_name`, constructing and
        loading it on first access.
        """
        existing = self._instances.get(model_name)
        if existing is not None and existing.is_loaded:
            return existing

        with self._lock:
            existing = self._instances.get(model_name)
            if existing is not None and existing.is_loaded:
                return existing

            model_config = self._settings.get_model_config(model_name)
            if model_config is None:
                raise ModelNotRegisteredError(
                    f"No configuration found for model '{model_name}'",
                    details={"model_name": model_name},
                )
            if not model_config.enabled:
                raise ModelNotRegisteredError(
                    f"Model '{model_name}' is disabled in configuration",
                    details={"model_name": model_name},
                )

            instance = self._model_registry.create(
                model_name,
                model_config=model_config,
                device_manager=self._device_manager,
                checkpoint_manager=self._checkpoint_manager,
                dependency_checker=self._dependency_checker,
            )
            instance.load(auto_download=auto_download)
            self._instances[model_name] = instance
            return instance

    def get_birefnet(self, *, auto_download: bool = True) -> BaseModel:
        return self.get(_BIREFNET, auto_download=auto_download)

    def get_densepose(self, *, auto_download: bool = True) -> BaseModel:
        return self.get(_DENSEPOSE, auto_download=auto_download)

    def get_dwpose(self, *, auto_download: bool = True) -> BaseModel:
        return self.get(_DWPOSE, auto_download=auto_download)

    def get_schp(self, *, auto_download: bool = True) -> BaseModel:
        return self.get(_SCHP, auto_download=auto_download)

    def get_sam2(self, *, auto_download: bool = True) -> BaseModel:
        return self.get(_SAM2, auto_download=auto_download)

    def get_insightface(self, *, auto_download: bool = True) -> BaseModel:
        return self.get(_INSIGHTFACE, auto_download=auto_download)

    def get_instantid(self, *, auto_download: bool = True) -> BaseModel:
        return self.get(_INSTANTID, auto_download=auto_download)

    def get_idmvton(self, *, auto_download: bool = True) -> BaseModel:
        return self.get(_IDM_VTON, auto_download=auto_download)

    def preload(self, model_names: list[str], *, auto_download: bool = True) -> None:
        """Eagerly load a set of models — typically called at application
        startup to avoid first-request latency.
        """
        for name in model_names:
            logger.info("Preloading model '{}'...", name)
            self.get(name, auto_download=auto_download)

    def unload_all(self) -> None:
        with self._lock:
            for name, instance in self._instances.items():
                logger.info("Unloading model '{}'...", name)
                instance.unload()
            self._instances.clear()

    def is_loaded(self, model_name: str) -> bool:
        instance = self._instances.get(model_name)
        return instance is not None and instance.is_loaded

    def loaded_models(self) -> list[str]:
        """Return the model names currently resident in memory."""
        return [name for name, inst in self._instances.items() if inst.is_loaded]