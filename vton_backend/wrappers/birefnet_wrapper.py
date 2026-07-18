"""Domain-level wrapper around `BiRefNetModel`.

Converts the model's raw soft alpha matte into a binary garment mask and a
transparent (RGBA) cutout PNG-ready array, which is what the virtual
try-on pipeline needs to composite garments cleanly onto a person image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from vton_backend.core.exceptions import WrapperError
from vton_backend.core.logger import get_logger
from vton_backend.models.birefnet_model import RawMatteOutput
from vton_backend.wrappers.base_wrapper import BaseWrapper

logger = get_logger(__name__)

_DEFAULT_MASK_THRESHOLD = 0.5


@dataclass(slots=True)
class GarmentSegmentationInput:
    image: np.ndarray
    color_format: Literal["BGR", "RGB"] = "RGB"
    mask_threshold: float = _DEFAULT_MASK_THRESHOLD


@dataclass(slots=True)
class GarmentSegmentationResult:
    """Domain output of garment/background segmentation.

    Attributes:
        alpha_matte: (H, W) float32 in [0, 1], soft matte as produced by
            the network (useful for edge-aware compositing).
        garment_mask: (H, W) uint8, binary 0/255 mask thresholded from the
            matte.
        rgba_cutout: (H, W, 4) uint8, the original image (in the color
            format requested at input) with the alpha channel set from
            `alpha_matte` — ready to be saved directly as a transparent PNG.
    """

    alpha_matte: np.ndarray
    garment_mask: np.ndarray
    rgba_cutout: np.ndarray

    def to_transparent_png_array(self) -> np.ndarray:
        """Alias retained for call-site clarity when the intent is
        specifically "give me the PNG-ready RGBA array".
        """
        return self.rgba_cutout


class BiRefNetWrapper(BaseWrapper[GarmentSegmentationInput, GarmentSegmentationResult]):
    """Adapts `BiRefNetModel` for use by services/orchestrator code."""

    def __init__(self, model) -> None:
        super().__init__(model)
        self._last_image_for_compositing: np.ndarray | None = None
        self._last_mask_threshold: float = _DEFAULT_MASK_THRESHOLD

    def preprocess(self, domain_input: GarmentSegmentationInput) -> np.ndarray:
        image = domain_input.image
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise WrapperError(
                "BiRefNetWrapper expects an (H, W, 3) np.ndarray image",
                details={"wrapper": self.wrapper_name},
            )
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        # BiRefNet expects RGB; keep a copy of what the *caller* wants back
        # for compositing (their original color_format) separate from what
        # we feed the network.
        rgb_image = image if domain_input.color_format == "RGB" else image[:, :, ::-1]
        self._last_image_for_compositing = np.ascontiguousarray(image)
        self._last_mask_threshold = domain_input.mask_threshold
        return np.ascontiguousarray(rgb_image)

    def postprocess(self, raw_output: RawMatteOutput) -> GarmentSegmentationResult:
        matte = raw_output.matte
        threshold = self._last_mask_threshold
        garment_mask = np.where(matte >= threshold, 255, 0).astype(np.uint8)

        source_image = self._last_image_for_compositing
        if source_image is None:
            raise WrapperError(
                "BiRefNetWrapper.postprocess called without a preceding "
                "preprocess() call in the same run()",
                details={"wrapper": self.wrapper_name},
            )

        alpha_channel = (matte * 255.0).clip(0, 255).astype(np.uint8)
        rgba_cutout = np.dstack([source_image, alpha_channel])

        logger.debug(
            "BiRefNetWrapper produced garment mask covering {:.1%} of the frame.",
            float(np.count_nonzero(garment_mask)) / garment_mask.size,
        )
        return GarmentSegmentationResult(
            alpha_matte=matte,
            garment_mask=garment_mask,
            rgba_cutout=rgba_cutout,
        )
