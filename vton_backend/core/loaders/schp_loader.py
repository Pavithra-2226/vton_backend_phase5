"""
core/loaders/schp_loader.py

SCHP (Self-Correction Human Parsing, LIP checkpoint) loader.
Runtime: ONNX Runtime, no PyTorch dependency at inference time.
"""

import logging
from typing import Any

import numpy as np

from .base_loader import BaseLoader
from .device_manager import DeviceManager
from vton_backend.config.settings import Settings

settings = Settings()

logger = logging.getLogger(__name__)

_SCHP_INPUT_SIZE = (473, 473)  # (H, W) — confirmed via sess.get_inputs()[0].shape
_SCHP_MEAN = np.array([0.406, 0.456, 0.485], dtype=np.float32)  # BGR order, ImageNet-style
_SCHP_STD = np.array([0.225, 0.224, 0.229], dtype=np.float32)


class SCHPLoader(BaseLoader):
    """Loader for SCHP human-parsing segmentation (ONNX Runtime)."""

    def __init__(self):
        super().__init__(model_name="SCHP")

    # ------------------------------------------------------------------

    def _load_model(self, device: Any) -> Any:
        import onnxruntime as ort

        onnx_path = settings.CHECKPOINT_PATHS["schp"]["onnx"]
        if not onnx_path.exists():
            raise FileNotFoundError(f"SCHP checkpoint missing at {onnx_path}")

        providers = DeviceManager.detect_onnx_providers()
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = settings.ONNX_RUNTIME_SETTINGS["intra_op_num_threads"]

        return ort.InferenceSession(str(onnx_path), sess_options=sess_options, providers=providers)

    def _predict(self, model: Any, image, **kwargs) -> Any:
        """
        Args:
            image: (H, W, 3) uint8 RGB image, as produced by
                   SCHPWrapper.preprocess() — not yet resized/normalized.

        Returns:
            List of ONNX Runtime outputs -- the 20-class LIP parsing map
            (per-pixel class logits/argmax depending on how the graph
            was exported).
        """
        import cv2

        target_h, target_w = _SCHP_INPUT_SIZE
        resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # SCHP/LIP training pipeline normalizes in BGR order
        bgr = resized[:, :, ::-1].astype(np.float32) / 255.0
        normalized = (bgr - _SCHP_MEAN) / _SCHP_STD

        # HWC -> CHW -> NCHW, and ensure float32 (fixes the ONNXRuntimeError)
        blob = normalized.transpose(2, 0, 1)[None].astype(np.float32)

        input_name = model.get_inputs()[0].name
        return model.run(None, {input_name: blob})

    def _resolve_device(self):
        return DeviceManager.detect_torch_device()

    def _unload_model(self) -> None:
        self._model = None