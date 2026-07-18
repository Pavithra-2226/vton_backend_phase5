"""
core/loaders/dwpose_loader.py

DWPose whole-body pose estimation loader (ONNX Runtime).

Two ONNX graphs are involved:
    - yolox_l.onnx        : person detector, produces bounding boxes
    - dw-ll_ucoco_384.onnx : pose estimator, produces keypoints per box
"""

import logging
from typing import Any, Dict

from .base_loader import BaseLoader
from .device_manager import DeviceManager
from vton_backend.config.settings import Settings

settings = Settings()

logger = logging.getLogger(__name__)


class DWPoseLoader(BaseLoader):
    """Loader for DWPose (detector + pose estimator ONNX sessions)."""

    def __init__(self):
        super().__init__(model_name="DWPose")

    # ------------------------------------------------------------------

    def _load_model(self, device: Any) -> Dict[str, Any]:
        import onnxruntime as ort

        pose_path = settings.CHECKPOINT_PATHS["dwpose"]["pose_onnx"]
        detector_path = settings.CHECKPOINT_PATHS["dwpose"]["detector_onnx"]

        if not detector_path.exists():
            raise FileNotFoundError(f"DWPose detector ONNX model missing at {detector_path}")
        if not pose_path.exists():
            raise FileNotFoundError(f"DWPose pose ONNX model missing at {pose_path}")

        providers = DeviceManager.detect_onnx_providers()
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = settings.ONNX_RUNTIME_SETTINGS["intra_op_num_threads"]

        detector_session = ort.InferenceSession(
            str(detector_path), sess_options=sess_options, providers=providers
        )
        pose_session = ort.InferenceSession(
            str(pose_path), sess_options=sess_options, providers=providers
        )

        return {"detector": detector_session, "pose": pose_session}

    def _predict(self, model: Dict[str, Any], image, **kwargs) -> Dict[str, Any]:
        """
        Args:
            image: preprocessed numpy array batch matching each ONNX
                   graph's expected input shape/dtype.

        Returns:
            dict with raw "boxes" (from the detector) and "keypoints"
            (from the pose estimator) ONNX Runtime outputs.
        """
        detector_session = model["detector"]
        pose_session = model["pose"]

        detector_input_name = detector_session.get_inputs()[0].name
        boxes = detector_session.run(None, {detector_input_name: image})

        pose_input_name = pose_session.get_inputs()[0].name
        keypoints = pose_session.run(None, {pose_input_name: image})

        return {"boxes": boxes, "keypoints": keypoints}

    def _resolve_device(self):
        # DWPose runs entirely on ONNX Runtime; providers (not a torch
        # device) determine placement, but we still track a torch device
        # for logging consistency across loaders.
        return DeviceManager.detect_torch_device()

    def _unload_model(self) -> None:
        # ONNX Runtime sessions release native resources on garbage
        # collection; explicitly drop references here.
        self._model = None
