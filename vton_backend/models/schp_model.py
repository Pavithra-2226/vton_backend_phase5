"""SCHP (Self-Correction Human Parsing) model integration: pixel-level human
parsing into the 20-class LIP (Look Into Person) label schema.

Architecture notes
-------------------
The reference SCHP implementation is a PyTorch ResNet-101 + context
encoding decoder network. For deployment simplicity and to keep this
integration consistent with the rest of Phase 2 (uniform CPU/GPU handling
via `onnx_session_factory`), this model expects an ONNX export of SCHP's
LIP-schema checkpoint (`models.schp_human_parsing.checkpoint_filename`,
e.g. `schp_lip.onnx`): a single input (1, 3, H, W) normalized RGB image,
single output (1, 20, H, W) per-pixel class logits.

LIP 20-class label schema (index: name):
    0 Background        1 Hat              2 Hair            3 Glove
    4 Sunglasses        5 Upper-clothes    6 Dress           7 Coat
    8 Socks             9 Pants           10 Jumpsuits      11 Scarf
   12 Skirt            13 Face            14 Left-arm       15 Right-arm
   16 Left-leg         17 Right-leg       18 Left-shoe      19 Right-shoe
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from vton_backend.core.logger import get_logger
from vton_backend.models.base_model import BaseModel, ModelMetadata
from vton_backend.utils.checkpoint_manager import CheckpointInfo
from vton_backend.utils.dependency_checker import DependencySpec
from vton_backend.utils.device_manager import ResolvedDevice
from vton_backend.utils.onnx_session_factory import create_onnx_session

logger = get_logger(__name__)

_DEFAULT_INPUT_SIZE = (473, 473)  # (width, height) — SCHP's native LIP input size
_IMAGENET_MEAN = np.array([0.406, 0.456, 0.485], dtype=np.float32)  # BGR order
_IMAGENET_STD = np.array([0.225, 0.224, 0.229], dtype=np.float32)  # BGR order


class LIPLabel(IntEnum):
    BACKGROUND = 0
    HAT = 1
    HAIR = 2
    GLOVE = 3
    SUNGLASSES = 4
    UPPER_CLOTHES = 5
    DRESS = 6
    COAT = 7
    SOCKS = 8
    PANTS = 9
    JUMPSUITS = 10
    SCARF = 11
    SKIRT = 12
    FACE = 13
    LEFT_ARM = 14
    RIGHT_ARM = 15
    LEFT_LEG = 16
    RIGHT_LEG = 17
    LEFT_SHOE = 18
    RIGHT_SHOE = 19


LIP_LABEL_NAMES: tuple[str, ...] = (
    "Background", "Hat", "Hair", "Glove", "Sunglasses", "Upper-clothes",
    "Dress", "Coat", "Socks", "Pants", "Jumpsuits", "Scarf", "Skirt",
    "Face", "Left-arm", "Right-arm", "Left-leg", "Right-leg", "Left-shoe",
    "Right-shoe",
)

UPPER_BODY_LABELS: frozenset[int] = frozenset(
    {
        LIPLabel.UPPER_CLOTHES,
        LIPLabel.DRESS,
        LIPLabel.COAT,
        LIPLabel.JUMPSUITS,
        LIPLabel.SCARF,
    }
)
LOWER_BODY_LABELS: frozenset[int] = frozenset(
    {
        LIPLabel.PANTS,
        LIPLabel.SKIRT,
        LIPLabel.LEFT_LEG,
        LIPLabel.RIGHT_LEG,
        LIPLabel.LEFT_SHOE,
        LIPLabel.RIGHT_SHOE,
        LIPLabel.SOCKS,
    }
)

# Standard LIP color palette (BGR) used for human-readable visualization of
# the parsing map, matching the widely-used SCHP reference palette.
LIP_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0), (0, 0, 128), (0, 128, 0), (0, 128, 128), (128, 0, 0),
    (128, 0, 128), (128, 128, 0), (128, 128, 128), (0, 0, 64), (0, 0, 192),
    (0, 128, 64), (0, 128, 192), (128, 0, 64), (128, 0, 192), (128, 128, 64),
    (128, 128, 192), (0, 64, 0), (0, 64, 128), (0, 192, 0), (0, 192, 128),
)


@dataclass(slots=True)
class SCHPHandle:
    session: object
    input_name: str
    output_name: str
    input_size: tuple[int, int]  # (width, height)


@dataclass(slots=True)
class RawParsingOutput:
    parsing_map: np.ndarray  # (H, W) int32, LIP label per pixel, original res
    class_logits: np.ndarray  # (20, H, W) float32, original res (for confidence use)


class SCHPModel(BaseModel[np.ndarray, RawParsingOutput]):
    """Per-pixel human parsing into the 20-class LIP schema via ONNX Runtime."""

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="schp_human_parsing",
            version="lip",
            task="human_parsing",
            description=(
                "Self-Correction Human Parsing: 20-class (LIP schema) "
                "per-pixel human parsing."
            ),
            tags=("parsing", "segmentation", "human", "onnx"),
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
    ) -> SCHPHandle:
        session = create_onnx_session(checkpoint_info.path, device)
        input_meta = session.get_inputs()[0]
        output_meta = session.get_outputs()[0]

        configured_size = self._config.extra_params.get("input_size")
        if configured_size:
            input_size = (int(configured_size[0]), int(configured_size[1]))
        else:
            input_size = _DEFAULT_INPUT_SIZE

        handle = SCHPHandle(
            session=session,
            input_name=input_meta.name,
            output_name=output_meta.name,
            input_size=input_size,
        )
        logger.info(
            "SCHP loaded ({}), input_size={}.",
            checkpoint_info.path.name,
            input_size,
        )
        return handle

    def _predict_impl(
        self, model_handle: SCHPHandle, inputs: np.ndarray
    ) -> RawParsingOutput:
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

        logits = model_handle.session.run(
            [model_handle.output_name], {model_handle.input_name: blob}
        )[0]
        if logits.ndim == 4:
            logits = logits[0]  # (20, H, W)

        logits_full = np.stack(
            [
                cv2.resize(
                    logits[c], (img_w, img_h), interpolation=cv2.INTER_LINEAR
                )
                for c in range(logits.shape[0])
            ],
            axis=0,
        )
        parsing_map = np.argmax(logits_full, axis=0).astype(np.int32)

        return RawParsingOutput(parsing_map=parsing_map, class_logits=logits_full)

    def _unload_impl(self, model_handle: SCHPHandle) -> None:
        return None
