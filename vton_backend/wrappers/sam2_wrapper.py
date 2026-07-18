"""Domain-level wrapper around `SAM2Model`.

Adapts a domain-level `SAM2Input` (an image plus a point/box prompt) into
the `SAM2RawInput` the model expects, and converts the raw predicted mask
into a `SAM2SegmentationResult` with a convenience coverage ratio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vton_backend.core.exceptions import WrapperError
from vton_backend.core.logger import get_logger
from vton_backend.models.sam2 import RawSAM2Output, SAM2RawInput
from vton_backend.wrappers.base_wrapper import BaseWrapper

logger = get_logger(__name__)


@dataclass(slots=True)
class SAM2Input:
    """Domain-level input to the SAM2 wrapper.

    Exactly one of `prompt_box` / `prompt_points` must be provided (both
    may be provided together, per SAM2's own API, to further refine a box
    prompt with additional foreground/background points).

    Attributes:
        image: (H, W, 3) image to segment.
        color_format: Channel order of `image` as provided by the caller.
        prompt_box: (x1, y1, x2, y2) box prompt in pixel coordinates.
        prompt_points: [(x, y), ...] point prompts in pixel coordinates.
        prompt_point_labels: Per-point label (1 = foreground, 0 =
            background), same length as `prompt_points`.
        multimask_output: If True, SAM2 returns 3 candidate masks and the
            highest-scoring one is kept; if False, a single mask is
            returned directly. Multimask tends to be more robust for
            ambiguous prompts (e.g. a single click).
    """

    image: np.ndarray
    color_format: str = "RGB"
    prompt_box: tuple[float, float, float, float] | None = None
    prompt_points: list[tuple[float, float]] | None = None
    prompt_point_labels: list[int] | None = None
    multimask_output: bool | None = None


@dataclass(slots=True)
class SAM2SegmentationResult:
    """Domain output: the predicted binary mask plus its confidence."""

    mask: np.ndarray  # (H, W) uint8, 0/255
    score: float

    @property
    def coverage_ratio(self) -> float:
        return float(np.count_nonzero(self.mask)) / self.mask.size


class SAM2Wrapper(BaseWrapper[SAM2Input, SAM2SegmentationResult]):
    """Adapts `SAM2Model` for use by services/orchestrator code."""

    def preprocess(self, domain_input: SAM2Input) -> SAM2RawInput:
        image = domain_input.image
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise WrapperError(
                "SAM2Wrapper expects `image` to be an (H, W, 3) np.ndarray",
                details={"wrapper": self.wrapper_name},
            )
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if domain_input.color_format == "BGR":
            image = image[:, :, ::-1]

        if domain_input.prompt_box is None and not domain_input.prompt_points:
            raise WrapperError(
                "SAM2Wrapper requires at least one of prompt_box / "
                "prompt_points",
                details={"wrapper": self.wrapper_name},
            )
        if domain_input.prompt_points and not domain_input.prompt_point_labels:
            raise WrapperError(
                "SAM2Wrapper requires prompt_point_labels when "
                "prompt_points is provided",
                details={"wrapper": self.wrapper_name},
            )
        if (
            domain_input.prompt_points
            and domain_input.prompt_point_labels
            and len(domain_input.prompt_points) != len(domain_input.prompt_point_labels)
        ):
            raise WrapperError(
                "SAM2Wrapper requires prompt_points and "
                "prompt_point_labels to be the same length",
                details={"wrapper": self.wrapper_name},
            )

        return SAM2RawInput(
            image=np.ascontiguousarray(image),
            prompt_box=domain_input.prompt_box,
            prompt_points=domain_input.prompt_points,
            prompt_point_labels=domain_input.prompt_point_labels,
            multimask_output=domain_input.multimask_output,
        )

    def postprocess(self, raw_output: RawSAM2Output) -> SAM2SegmentationResult:
        logger.debug(
            "SAM2Wrapper produced a mask with score={:.3f}.", raw_output.score
        )
        return SAM2SegmentationResult(mask=raw_output.mask, score=raw_output.score)
