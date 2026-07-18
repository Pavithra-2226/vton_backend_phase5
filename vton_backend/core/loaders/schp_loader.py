"""
core/loaders/schp_loader.py

SCHP (Self-Correction Human Parsing, LIP checkpoint) loader.
Runtime: ONNX Runtime, no PyTorch dependency at inference time.
"""

import logging
from typing import Any

from .base_loader import BaseLoader
from .device_manager import DeviceManager
from vton_backend.config.settings import Settings

settings = Settings()

logger = logging.getLogger(__name__)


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
            image: preprocessed numpy array matching schp_lip.onnx's
                   expected input shape (typically NCHW, normalized RGB).

        Returns:
            List of ONNX Runtime outputs -- the 20-class LIP parsing map
            (per-pixel class logits/argmax depending on how the graph
            was exported).
        """
        input_name = model.get_inputs()[0].name
        return model.run(None, {input_name: image})

    def _resolve_device(self):
        return DeviceManager.detect_torch_device()

    def _unload_model(self) -> None:
        self._model = None
