"""
core/loaders/insightface_loader.py

InsightFace face detection + recognition loader (ONNX Runtime).

Two ONNX graphs are involved:
    - det_10g.onnx   : face detection, produces bounding boxes + landmarks
    - w600k_r50.onnx : face recognition, produces identity embeddings
"""

import logging
from typing import Any, Dict

from .base_loader import BaseLoader
from .device_manager import DeviceManager
from vton_backend.config.settings import Settings

settings = Settings()

logger = logging.getLogger(__name__)


class InsightFaceLoader(BaseLoader):
    """Loader for InsightFace (detection + recognition ONNX sessions)."""

    def __init__(self):
        super().__init__(model_name="InsightFace")

    # ------------------------------------------------------------------

    def _load_model(self, device: Any) -> Dict[str, Any]:
        import onnxruntime as ort

        det_path = settings.CHECKPOINT_PATHS["insightface"]["detection_onnx"]
        rec_path = settings.CHECKPOINT_PATHS["insightface"]["recognition_onnx"]

        if not det_path.exists():
            raise FileNotFoundError(f"InsightFace detection ONNX model missing at {det_path}")
        if not rec_path.exists():
            raise FileNotFoundError(f"InsightFace recognition ONNX model missing at {rec_path}")

        providers = DeviceManager.detect_onnx_providers()
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = settings.ONNX_RUNTIME_SETTINGS["intra_op_num_threads"]

        detection_session = ort.InferenceSession(
            str(det_path), sess_options=sess_options, providers=providers
        )
        recognition_session = ort.InferenceSession(
            str(rec_path), sess_options=sess_options, providers=providers
        )

        return {"detection": detection_session, "recognition": recognition_session}

    def _predict(self, model: Dict[str, Any], image, **kwargs) -> Dict[str, Any]:
        """
        Args:
            image: preprocessed numpy array batch for the detection graph.
                   `aligned_face` (kwarg): preprocessed aligned-face crop
                   for the recognition graph. If omitted, only detection
                   is run.

        Returns:
            dict with "detections" (boxes/landmarks/scores) and, when an
            aligned face crop is supplied, "embedding" (512-d identity
            embedding).
        """
        detection_session = model["detection"]
        det_input_name = detection_session.get_inputs()[0].name
        detections = detection_session.run(None, {det_input_name: image})

        result: Dict[str, Any] = {"detections": detections}

        aligned_face = kwargs.get("aligned_face")
        if aligned_face is not None:
            recognition_session = model["recognition"]
            rec_input_name = recognition_session.get_inputs()[0].name
            embedding = recognition_session.run(None, {rec_input_name: aligned_face})
            result["embedding"] = embedding

        return result

    def _resolve_device(self):
        return DeviceManager.detect_torch_device()

    def _unload_model(self) -> None:
        self._model = None
