"""BiRefNet model integration: high-accuracy dichotomous (foreground vs.
background) image segmentation, used here for garment cutout / background
removal.

Architecture notes
-------------------
BiRefNet is a bilateral reference transformer segmentation network. This
integration expects an ONNX export
(`models.birefnet.checkpoint_filename`, e.g. `birefnet.onnx`) with a single
input `(1, 3, H, W)` normalized RGB image and a single output `(1, 1, H, W)`
matte in `[0, 1]` (sigmoid already applied, or raw logits — both are
handled; see `_predict_impl`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vton_backend.core.logger import get_logger
from vton_backend.models.base_model import BaseModel, ModelMetadata
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencySpec
from vton_backend.utils.device_manager import ResolvedDevice
from vton_backend.utils.onnx_session_factory import create_onnx_session

logger = get_logger(__name__)

_DEFAULT_INPUT_SIZE = (1024, 1024)  # (width, height) — BiRefNet's native input
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # RGB order
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)  # RGB order


@dataclass(slots=True)
class BiRefNetHandle:
    session: object
    input_name: str
    output_name: str
    input_size: tuple[int, int]  # (width, height)


@dataclass(slots=True)
class RawMatteOutput:
    matte: np.ndarray  # (H, W) float32 in [0, 1], original resolution


class BiRefNetModel(BaseModel[np.ndarray, RawMatteOutput]):
    """Dichotomous foreground/background segmentation via ONNX Runtime."""

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="birefnet",
            version="general",
            task="background_removal",
            description=(
                "BiRefNet high-resolution dichotomous segmentation: produces "
                "a soft alpha matte for foreground (garment) cutout."
            ),
            tags=("segmentation", "matting", "background-removal", "onnx"),
        )

    @property
    def required_dependencies(self) -> list[DependencySpec]:
        return [
            DependencySpec(import_name="onnxruntime", min_version="1.15.0"),
            DependencySpec(import_name="cv2", package_name="opencv-python-headless"),
            DependencySpec(import_name="numpy"),
        ]

    def _load_impl(
        self, checkpoint_info: CheckpointInfo, device: ResolvedDevice
    ) -> BiRefNetHandle:
        session = create_onnx_session(checkpoint_info.path, device)
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]

        configured_size = self._config.extra_params.get("input_size")
        if configured_size:
            input_size = (int(configured_size[0]), int(configured_size[1]))
        else:
            input_size = _DEFAULT_INPUT_SIZE

        handle = BiRefNetHandle(
            session=session,
            input_name=input_meta.name,
            output_name=output_meta.name,
            input_size=input_size,
        )
        logger.info(
            "BiRefNet loaded ({}), input_size={}.",
            checkpoint_info.path.name,
            input_size,
        )
        return handle

    def _predict_impl(
        self, model_handle: BiRefNetHandle, inputs: np.ndarray
    ) -> RawMatteOutput:
        import cv2

        image = inputs
        img_h, img_w = image.shape[:2]
        target_w, target_h = model_handle.input_size

        resized = cv2.resize(
            image, (target_w, target_h), interpolation=cv2.INTER_LINEAR
        )
        normalized = resized.astype(np.float32) / 255.0
        normalized = (normalized - _IMAGENET_MEAN) / _IMAGENET_STD
        blob = normalized.transpose(2, 0, 1)[None].astype(np.float32)

        output = model_handle.session.run(
            [model_handle.output_name], {model_handle.input_name: blob}
        )[0]
        matte = np.squeeze(output).astype(np.float32)  # (H, W)

        # Some ONNX exports apply sigmoid in-graph, others export raw
        # logits. Detect which by range and normalize to a [0, 1] matte
        # either way, so downstream code always gets a probability map.
        if matte.min() < -1e-3 or matte.max() > 1.0 + 1e-3:
            matte = 1.0 / (1.0 + np.exp(-matte))

        matte_full = cv2.resize(
            matte, (img_w, img_h), interpolation=cv2.INTER_LINEAR
        )
        matte_full = np.clip(matte_full, 0.0, 1.0)
        return RawMatteOutput(matte=matte_full)

    def _unload_impl(self, model_handle: BiRefNetHandle) -> None:
        return None
