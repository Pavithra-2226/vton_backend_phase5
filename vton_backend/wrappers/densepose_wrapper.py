"""Domain-level wrapper around `DensePoseModel`.

Converts a plain image into the BGR `np.ndarray` Detectron2 expects, and
converts the model's raw per-instance IUV charts into a domain-level
`DensePoseResult` — including a full-image IUV composite and an optional
RGB visualization for debugging/preview purposes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vton_backend.core.exceptions import WrapperError
from vton_backend.core.logger import get_logger
from vton_backend.models.densepose_model import RawDensePoseOutput
from vton_backend.wrappers.base_wrapper import BaseWrapper

logger = get_logger(__name__)


@dataclass(slots=True)
class DensePoseInput:
    """Domain-level input to the DensePose wrapper.

    Attributes:
        image: Image data as an `np.ndarray` of shape (H, W, 3), uint8.
        color_format: Channel order of `image` as provided by the caller.
            Normalized to BGR (what Detectron2 expects) during preprocess.
    """

    image: np.ndarray
    color_format: Literal["BGR", "RGB"] = "RGB"


@dataclass(slots=True)
class DensePoseInstanceResult:
    """A single detected person's IUV chart, in domain (JSON-friendly) form."""

    bbox_xyxy: tuple[float, float, float, float]
    score: float
    labels: np.ndarray  # (H_box, W_box) uint8, body-part index [0..24]
    u: np.ndarray  # (H_box, W_box) float32, in [0, 1]
    v: np.ndarray  # (H_box, W_box) float32, in [0, 1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": list(self.bbox_xyxy),
            "score": self.score,
            "labels_shape": list(self.labels.shape),
        }


@dataclass(slots=True)
class DensePoseResult:
    """Domain output: every detected person's IUV chart for the input image."""

    image_height: int
    image_width: int
    instances: list[DensePoseInstanceResult] = field(default_factory=list)

    @property
    def instance_count(self) -> int:
        return len(self.instances)

    @property
    def primary_instance(self) -> DensePoseInstanceResult | None:
        """The most likely "subject" person: highest detection score."""
        if not self.instances:
            return None
        return max(self.instances, key=lambda inst: inst.score)

    def full_image_iuv(self) -> np.ndarray | None:
        """Composite the primary instance's IUV chart onto a full-image-sized
        (H, W, 3) uint8 array: channel 0 = I (part index, 0-255 scaled),
        channels 1-2 = U, V (0-255 scaled). Returns `None` if no instance
        was detected.
        """
        instance = self.primary_instance
        if instance is None:
            return None

        canvas = np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8)
        x1, y1, x2, y2 = (int(round(v)) for v in instance.bbox_xyxy)
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, self.image_width), min(y2, self.image_height)
        box_w, box_h = max(x2 - x1, 0), max(y2 - y1, 0)
        if box_w == 0 or box_h == 0:
            return canvas

        labels = instance.labels[:box_h, :box_w]
        u = instance.u[:box_h, :box_w]
        v = instance.v[:box_h, :box_w]

        canvas[y1:y2, x1:x2, 0] = labels
        canvas[y1:y2, x1:x2, 1] = np.clip(u * 255.0, 0, 255).astype(np.uint8)
        canvas[y1:y2, x1:x2, 2] = np.clip(v * 255.0, 0, 255).astype(np.uint8)
        return canvas

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_height": self.image_height,
            "image_width": self.image_width,
            "instance_count": self.instance_count,
            "instances": [inst.to_dict() for inst in self.instances],
        }


class DensePoseWrapper(BaseWrapper[DensePoseInput, DensePoseResult]):
    """Adapts `DensePoseModel` for use by services/orchestrator code."""

    def preprocess(self, domain_input: DensePoseInput) -> np.ndarray:
        image = domain_input.image
        if not isinstance(image, np.ndarray):
            raise WrapperError(
                "DensePoseWrapper expects `image` to be an np.ndarray",
                details={"wrapper": self.wrapper_name, "got_type": str(type(image))},
            )
        if image.ndim != 3 or image.shape[2] != 3:
            raise WrapperError(
                f"DensePoseWrapper expects an (H, W, 3) image, got shape "
                f"{image.shape}",
                details={"wrapper": self.wrapper_name, "shape": list(image.shape)},
            )

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        if domain_input.color_format == "RGB":
            image = image[:, :, ::-1]  # RGB -> BGR

        return np.ascontiguousarray(image)

    def postprocess(self, raw_output: RawDensePoseOutput) -> DensePoseResult:
        instances = [
            DensePoseInstanceResult(
                bbox_xyxy=tuple(float(v) for v in inst.bbox_xyxy.tolist()),
                score=float(inst.score),
                labels=inst.labels,
                u=inst.uv[0],
                v=inst.uv[1],
            )
            for inst in raw_output.instances
        ]
        logger.debug(
            "DensePoseWrapper produced {} instance(s) for a {}x{} image.",
            len(instances),
            raw_output.image_width,
            raw_output.image_height,
        )
        return DensePoseResult(
            image_height=raw_output.image_height,
            image_width=raw_output.image_width,
            instances=instances,
        )
