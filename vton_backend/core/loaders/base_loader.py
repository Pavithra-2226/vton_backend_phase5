"""
core/loaders/base_loader.py

Defines:
    - ModelLoadError:      raised when a checkpoint is missing/invalid
    - ModelNotLoadedError: raised when predict() is called before load()
    - SingletonABCMeta:    thread-safe singleton metaclass compatible with ABC
    - BaseLoader:          shared lazy-loading / unloading / predict contract
                           implemented by every model-specific loader
"""

import abc
import logging
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    """Raised when a model checkpoint is missing, corrupt, or fails to initialize."""


class ModelNotLoadedError(Exception):
    """Raised when predict() is invoked on a loader whose model has not been loaded yet."""


class SingletonABCMeta(abc.ABCMeta):
    """
    Thread-safe singleton metaclass.

    Combined with abc.ABCMeta so loader classes can be both abstract-safe
    and singletons: instantiating a given loader class more than once
    always returns the exact same object.
    """

    _instances: dict = {}
    _instances_lock = threading.Lock()

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            with cls._instances_lock:
                if cls not in cls._instances:
                    instance = super().__call__(*args, **kwargs)
                    cls._instances[cls] = instance
        return cls._instances[cls]


class BaseLoader(abc.ABC, metaclass=SingletonABCMeta):
    """
    Shared contract for every model loader in the HAIRA pipeline.

    Concrete subclasses only need to implement:
        _load_model(device) -> Any     : construct/load the model object
        _predict(model, *a, **kw) -> Any : run inference given the loaded model

    Everything else (lazy loading, thread safety, singleton behaviour,
    logging, unloading, error translation) is handled here so every
    loader behaves identically.
    """

    def __init__(self, model_name: str):
        self._model_name = model_name
        self._model: Optional[Any] = None
        self._device = None
        self._state_lock = threading.Lock()
        self._loaded = False

    # ------------------------------------------------------------------
    # Public lifecycle API
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Idempotently load the model. Safe to call from multiple threads."""
        if self._loaded:
            logger.info(f"{self._model_name} already loaded. Reusing existing instance.")
            return

        with self._state_lock:
            if self._loaded:
                logger.info(f"{self._model_name} already loaded. Reusing existing instance.")
                return

            logger.info(f"Loading {self._model_name}...")
            device = self._resolve_device()

            try:
                model = self._load_model(device)
            except FileNotFoundError as exc:
                raise ModelLoadError(str(exc)) from None
            except ModelLoadError:
                raise
            except Exception as exc:  # noqa: BLE001 - translate any load-time failure
                raise ModelLoadError(f"Failed to load {self._model_name}: {exc}") from exc

            self._model = model
            self._device = device
            self._loaded = True
            logger.info(f"{self._model_name} loaded successfully.")

    def unload(self) -> None:
        """Release the model and free any device memory it was holding."""
        with self._state_lock:
            if not self._loaded:
                logger.info(f"{self._model_name} is not loaded; nothing to unload.")
                return

            try:
                self._unload_model()
            finally:
                self._model = None
                self._loaded = False
                logger.info(f"{self._model_name} unloaded.")

    def predict(self, *args, **kwargs) -> Any:
        """Run inference. Raises ModelNotLoadedError if load() hasn't been called."""
        if not self._loaded or self._model is None:
            raise ModelNotLoadedError(
                f"{self._model_name} is not loaded. Call load() first, or access it "
                f"via ModelManager, which loads models automatically on first use."
            )
        return self._predict(self._model, *args, **kwargs)

    def is_loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_device(self):
        from .device_manager import DeviceManager

        return DeviceManager.detect_torch_device()

    def _unload_model(self) -> None:
        """
        Default cleanup: drop the Python reference and clear CUDA cache if
        torch + CUDA are present. Subclasses may override for extra cleanup
        (e.g. closing ONNX Runtime sessions, freeing Detectron2 predictors).
        """
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ------------------------------------------------------------------
    # Subclass contract
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def _load_model(self, device: Any) -> Any:
        """Construct and return the loaded model/session object for `device`."""

    @abc.abstractmethod
    def _predict(self, model: Any, *args, **kwargs) -> Any:
        """Run inference using the already-loaded `model` object."""
