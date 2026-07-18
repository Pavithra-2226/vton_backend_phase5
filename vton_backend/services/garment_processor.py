"""Garment Processor: prepares a raw garment photo for IDM-VTON.

Pipeline:

    Garment Image
      -> Garment Loader          (validate + normalize the incoming array)
      -> Garment Encoder          (BiRefNetWrapper: foreground/background
                                    dichotomous segmentation, reused as-is
                                    from Phase 2 — "encoder" here means the
                                    feature-extraction network, matching
                                    the Phase 4 spec's terminology, not a
                                    diffusion-model component)
      -> Garment Mask Validation  (coverage-ratio + non-empty sanity checks)
      -> Resize                   (to the configured IDM-VTON input canvas)
      -> Normalization             (background-composited RGB ready for the
                                    IP-Adapter image encoder)
      -> Quality Validation        (final dimension/aspect sanity checks)
      -> Processed Garment

This service sits above the wrapper/model layers (per the layering
documented in `services/base_service.py`): it composes the existing
`BiRefNetModel`/`BiRefNetWrapper` (loaded/cached exactly like every other
model, via `ModelManager` + `WrapperRegistry`) with garment-specific
validation and canvas-preparation logic that doesn't belong in the
general-purpose segmentation wrapper itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from vton_backend.config.settings import GarmentProcessingSettings
from vton_backend.core.exceptions import GarmentValidationError
from vton_backend.core.logger import get_logger
from vton_backend.orchestrator.model_manager import ModelManager
from vton_backend.services.base_service import BaseService
from vton_backend.wrappers.birefnet_wrapper import (
    GarmentSegmentationInput,
    GarmentSegmentationResult,
)
from vton_backend.wrappers.registry import WrapperRegistry

logger = get_logger(__name__)

_WHITE_BACKGROUND = 255


@dataclass(slots=True)
class GarmentProcessingRequest:
    """Input to `GarmentProcessor.process`."""

    garment_image: np.ndarray
    color_format: Literal["RGB", "BGR"] = "RGB"
    garment_category: Literal["upper_body", "lower_body", "dresses"] = "upper_body"


@dataclass(slots=True)
class ProcessedGarment:
    """Output of `GarmentProcessor.process`: a garment image ready to be
    used as IDM-VTON's IP-Adapter conditioning reference.

    Attributes:
        image: (H, W, 3) uint8 RGB, resized/normalized garment cutout
            composited onto a plain white background (mirrors the plain
            "product photo" backgrounds IDM-VTON's garment encoder was
            trained on).
        mask: (H, W) uint8 binary (0/255) garment foreground mask, at the
            same resized resolution as `image`.
        rgba_cutout: (H, W, 4) uint8, the resized garment with its native
            alpha channel — useful for callers that want to recomposite
            onto a different background themselves.
        mask_coverage_ratio: Fraction of pixels classified as foreground,
            in [0, 1] — surfaced for logging/QA even though validation
            already occurred.
        garment_category: Echoed from the request, for downstream prompt
            construction in `VirtualTryOnService`.
        width: Output canvas width in pixels.
        height: Output canvas height in pixels.
    """

    image: np.ndarray
    mask: np.ndarray
    rgba_cutout: np.ndarray
    mask_coverage_ratio: float
    garment_category: str
    width: int
    height: int

    def for_ip_adapter(self) -> np.ndarray:
        """Alias retained for call-site clarity: the RGB image is exactly
        what should be passed as `IDMVTONInput.garment_image`.
        """
        return self.image


class GarmentProcessor(BaseService):
    """Loads, segments, validates, resizes, and normalizes a garment image
    ahead of IDM-VTON inference.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        wrapper_registry: WrapperRegistry,
        settings: GarmentProcessingSettings,
    ) -> None:
        super().__init__()
        self._model_manager = model_manager
        self._wrapper_registry = wrapper_registry
        self._settings = settings

    def process(self, request: GarmentProcessingRequest) -> ProcessedGarment:
        """Run the full garment-preparation pipeline for `request`.

        Raises:
            GarmentValidationError: if the input image is malformed, the
                segmentation mask is empty/implausible, or the source
                image is too small to produce a usable result.
        """
        image = self._load(request)
        seg_result = self._run_birefnet(image)
        coverage_ratio = self._validate_mask(seg_result)

        resized_image, resized_mask, resized_rgba = self._resize(
            image, seg_result
        )
        normalized_image = self._normalize(resized_image, resized_mask)
        self._validate_quality(normalized_image)

        logger.info(
            "GarmentProcessor produced a {}x{} garment (category='{}', "
            "mask_coverage={:.1%}).",
            self._settings.target_width,
            self._settings.target_height,
            request.garment_category,
            coverage_ratio,
        )
        return ProcessedGarment(
            image=normalized_image,
            mask=resized_mask,
            rgba_cutout=resized_rgba,
            mask_coverage_ratio=coverage_ratio,
            garment_category=request.garment_category,
            width=self._settings.target_width,
            height=self._settings.target_height,
        )

    # ------------------------------------------------------------------
    # Garment Loader
    # ------------------------------------------------------------------
    def _load(self, request: GarmentProcessingRequest) -> np.ndarray:
        image = request.garment_image
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise GarmentValidationError(
                "GarmentProcessingRequest.garment_image must be an "
                "(H, W, 3) np.ndarray",
                details={"shape": None if not isinstance(image, np.ndarray) else list(image.shape)},
            )
        if image.shape[0] < self._settings.min_dimension_px or (
            image.shape[1] < self._settings.min_dimension_px
        ):
            raise GarmentValidationError(
                f"Garment image is smaller than the minimum required "
                f"dimension ({self._settings.min_dimension_px}px)",
                details={
                    "height": int(image.shape[0]),
                    "width": int(image.shape[1]),
                    "min_dimension_px": self._settings.min_dimension_px,
                },
            )
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if request.color_format == "BGR":
            image = image[:, :, ::-1]
        return np.ascontiguousarray(image)

    # ------------------------------------------------------------------
    # Garment Encoder / Feature Extraction (BiRefNet segmentation)
    # ------------------------------------------------------------------
    def _run_birefnet(self, image: np.ndarray) -> GarmentSegmentationResult:
        model = self._model_manager.get("birefnet")
        wrapper = self._wrapper_registry.create("birefnet", model)
        return wrapper.run(
            GarmentSegmentationInput(
                image=image,
                color_format="RGB",
                mask_threshold=self._settings.mask_threshold,
            )
        )

    # ------------------------------------------------------------------
    # Garment Mask Validation
    # ------------------------------------------------------------------
    def _validate_mask(self, seg_result: GarmentSegmentationResult) -> float:
        mask = seg_result.garment_mask
        coverage_ratio = float(np.count_nonzero(mask)) / mask.size

        if coverage_ratio < self._settings.min_mask_coverage_ratio:
            raise GarmentValidationError(
                "Garment segmentation produced an implausibly small "
                "foreground mask; the garment may not be clearly visible "
                "against its background",
                details={
                    "mask_coverage_ratio": coverage_ratio,
                    "min_mask_coverage_ratio": self._settings.min_mask_coverage_ratio,
                },
            )
        if coverage_ratio > self._settings.max_mask_coverage_ratio:
            raise GarmentValidationError(
                "Garment segmentation produced an implausibly large "
                "foreground mask (near-full-frame); the source image may "
                "not contain a clean background to remove",
                details={
                    "mask_coverage_ratio": coverage_ratio,
                    "max_mask_coverage_ratio": self._settings.max_mask_coverage_ratio,
                },
            )
        return coverage_ratio

    # ------------------------------------------------------------------
    # Resize
    # ------------------------------------------------------------------
    def _resize(
        self, image: np.ndarray, seg_result: GarmentSegmentationResult
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import cv2

        target_size = (self._settings.target_width, self._settings.target_height)
        resized_image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(
            seg_result.garment_mask, target_size, interpolation=cv2.INTER_NEAREST
        )
        resized_rgba = cv2.resize(
            seg_result.rgba_cutout, target_size, interpolation=cv2.INTER_AREA
        )
        return resized_image, resized_mask, resized_rgba

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(resized_image: np.ndarray, resized_mask: np.ndarray) -> np.ndarray:
        """Composite the garment cutout onto a plain white background,
        matching the clean product-photo style IDM-VTON's garment encoder
        expects, rather than leaving arbitrary/noisy original backgrounds
        in place.
        """
        alpha = (resized_mask.astype(np.float32) / 255.0)[..., None]
        background = np.full_like(resized_image, _WHITE_BACKGROUND)
        composited = resized_image.astype(np.float32) * alpha + background.astype(
            np.float32
        ) * (1.0 - alpha)
        return np.clip(composited, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Quality Validation
    # ------------------------------------------------------------------
    def _validate_quality(self, normalized_image: np.ndarray) -> None:
        height, width = normalized_image.shape[:2]
        if height != self._settings.target_height or width != self._settings.target_width:
            raise GarmentValidationError(
                "Normalized garment image does not match the configured "
                "target canvas size",
                details={
                    "expected": [
                        self._settings.target_width,
                        self._settings.target_height,
                    ],
                    "actual": [width, height],
                },
            )
        if not np.isfinite(normalized_image).all():
            raise GarmentValidationError(
                "Normalized garment image contains non-finite pixel values",
                details={},
            )
