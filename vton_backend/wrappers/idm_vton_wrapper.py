"""Domain-level wrapper around `IDMVTONModel`.

Adapts a domain-level `IDMVTONInput` — a person image + inpainting mask
(typically the garment-region mask produced by the existing
`SCHPWrapper`), a processed garment reference (typically produced by
`garment_processor.GarmentProcessor`, itself built on the existing
`BiRefNetWrapper`), and generation options — into the `IDMVTONRawInput`
the model expects, and converts the raw generated image into a
JSON/service-friendly `TryOnResult`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from vton_backend.core.exceptions import WrapperError
from vton_backend.core.logger import get_logger
from vton_backend.models.idm_vton import IDMVTONRawInput, RawIDMVTONOutput
from vton_backend.wrappers.base_wrapper import BaseWrapper

logger = get_logger(__name__)


@dataclass(slots=True)
class IDMVTONInput:
    """Domain-level input to the IDM-VTON wrapper.

    Attributes:
        person_image: (H, W, 3) uint8 image to be inpainted (the person,
            after any preceding identity/pose normalization stages).
        person_mask: (H, W) uint8 binary (0/255) mask identifying the
            garment region to regenerate. 255 = regenerate this pixel.
        garment_image: (H, W, 3) uint8 garment reference image (ideally a
            clean background-removed cutout, e.g. from
            `garment_processor.ProcessedGarment.for_ip_adapter()`), used as
            the IP-Adapter / garment-encoder conditioning image.
        garment_description: Free-text description of the garment (e.g.
            "a red long-sleeve cotton shirt"), used as the diffusion text
            prompt.
        color_format: Channel order of `person_image`/`garment_image` as
            provided by the caller. Normalized to RGB during preprocess.
        negative_prompt: Text describing generation artifacts to avoid.
        options: Free-form generation overrides (num_inference_steps,
            guidance_scale, strength, ip_adapter_scale, seed, output_width,
            output_height).
    """

    person_image: np.ndarray
    person_mask: np.ndarray
    garment_image: np.ndarray
    garment_description: str
    color_format: Literal["RGB", "BGR"] = "RGB"
    negative_prompt: str = ""
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TryOnResult:
    """Domain output: the raw, synthesized virtual try-on image."""

    image: np.ndarray  # (H, W, 3) uint8, RGB
    seed_used: int
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed_used": self.seed_used,
            "width": self.width,
            "height": self.height,
        }


class IDMVTONWrapper(BaseWrapper[IDMVTONInput, TryOnResult]):
    """Adapts `IDMVTONModel` for use by services/orchestrator code."""

    def preprocess(self, domain_input: IDMVTONInput) -> IDMVTONRawInput:
        person_image = self._validate_image(
            domain_input.person_image, "person_image"
        )
        garment_image = self._validate_image(
            domain_input.garment_image, "garment_image"
        )
        person_mask = self._validate_mask(domain_input.person_mask)

        if domain_input.color_format == "BGR":
            person_image = person_image[:, :, ::-1]
            garment_image = garment_image[:, :, ::-1]

        if not domain_input.garment_description or not domain_input.garment_description.strip():
            raise WrapperError(
                "IDMVTONWrapper requires a non-empty garment_description",
                details={"wrapper": self.wrapper_name},
            )

        options = domain_input.options
        return IDMVTONRawInput(
            person_image=np.ascontiguousarray(person_image),
            person_mask=np.ascontiguousarray(person_mask),
            garment_image=np.ascontiguousarray(garment_image),
            garment_description=domain_input.garment_description,
            negative_prompt=domain_input.negative_prompt,
            num_inference_steps=options.get("num_inference_steps"),
            guidance_scale=options.get("guidance_scale"),
            strength=options.get("strength"),
            ip_adapter_scale=options.get("ip_adapter_scale"),
            seed=options.get("seed"),
            output_width=int(
                options.get("output_width", person_image.shape[1])
            ),
            output_height=int(
                options.get("output_height", person_image.shape[0])
            ),
        )

    def postprocess(self, raw_output: RawIDMVTONOutput) -> TryOnResult:
        height, width = raw_output.image.shape[:2]
        logger.debug(
            "IDMVTONWrapper produced a {}x{} try-on image (seed={}).",
            width,
            height,
            raw_output.seed_used,
        )
        return TryOnResult(
            image=raw_output.image,
            seed_used=raw_output.seed_used,
            width=width,
            height=height,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _validate_image(image: np.ndarray, field_name: str) -> np.ndarray:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise WrapperError(
                f"IDMVTONWrapper expects `{field_name}` to be an (H, W, 3) "
                f"np.ndarray",
                details={"wrapper": "IDMVTONWrapper", "field": field_name},
            )
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image

    @staticmethod
    def _validate_mask(mask: np.ndarray) -> np.ndarray:
        if not isinstance(mask, np.ndarray) or mask.ndim != 2:
            raise WrapperError(
                "IDMVTONWrapper expects `person_mask` to be an (H, W) "
                "np.ndarray",
                details={"wrapper": "IDMVTONWrapper"},
            )
        if mask.dtype != np.uint8:
            mask = np.clip(mask, 0, 255).astype(np.uint8)
        if not np.any(mask > 0):
            raise WrapperError(
                "IDMVTONWrapper requires a non-empty person_mask (at least "
                "one pixel to regenerate)",
                details={"wrapper": "IDMVTONWrapper"},
            )
        return mask
