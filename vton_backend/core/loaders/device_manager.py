"""
core/loaders/device_manager.py

Detects the best available compute device once and caches the result,
so every loader in the pipeline agrees on the same device without
re-probing hardware on every call.

Supports:
    - PyTorch device resolution: CUDA > Apple MPS > CPU
    - ONNX Runtime execution-provider resolution: CUDA EP > CPU EP
    - A manual override via config.settings.FORCE_DEVICE (e.g. "cpu"),
      which is useful on the memory-constrained CPU-only dev machine.
"""

import logging
import threading
from typing import List

logger = logging.getLogger(__name__)


class DeviceManager:
    """Static/class-level device resolver shared by all loaders."""

    _torch_device = None
    _onnx_providers: List[str] = None
    _lock = threading.Lock()

    @classmethod
    def detect_torch_device(cls):
        """Return a torch.device, detecting CUDA / MPS / CPU on first call."""
        if cls._torch_device is not None:
            return cls._torch_device

        with cls._lock:
            if cls._torch_device is not None:
                return cls._torch_device

            import torch
            from vton_backend.config.settings import Settings

            settings = Settings()

            forced = getattr(settings, "FORCE_DEVICE", "auto")

            if forced and forced.lower() != "auto":
                device = torch.device(forced.lower())
                logger.info(f"Device forced via configuration: {device}")
                cls._torch_device = device
                return device

            if torch.cuda.is_available():
                device = torch.device("cuda")
                logger.info("Using CUDA.")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = torch.device("mps")
                logger.info("Using Apple MPS.")
            else:
                device = torch.device("cpu")
                logger.info("Using CPU.")

            cls._torch_device = device
            return device

    @classmethod
    def detect_onnx_providers(cls) -> List[str]:
        """Return an ordered list of ONNX Runtime execution providers."""
        if cls._onnx_providers is not None:
            return cls._onnx_providers

        with cls._lock:
            if cls._onnx_providers is not None:
                return cls._onnx_providers

            import onnxruntime as ort
            from vton_backend.config.settings import Settings

            settings = Settings()

            forced = getattr(settings, "FORCE_DEVICE", "auto")
            available = ort.get_available_providers()
            providers: List[str] = []

            if forced and forced.lower() == "cpu":
                providers = ["CPUExecutionProvider"]
            else:
                if "CUDAExecutionProvider" in available:
                    providers.append("CUDAExecutionProvider")
                providers.append("CPUExecutionProvider")

            logger.info(f"ONNX Runtime providers resolved: {providers}")
            cls._onnx_providers = providers
            return providers

    @classmethod
    def reset(cls) -> None:
        """Clear cached device resolution. Intended for tests only."""
        with cls._lock:
            cls._torch_device = None
            cls._onnx_providers = None
